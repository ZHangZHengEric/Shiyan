"""Learn a spatially overlapping native-resolution readout of a fixed 2048-D video packet."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from frame_anchor_readout import FrameAnchorReadout
from prepare_train_grids import Segments
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu, projection_groups
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec
from surface_readout import render_surface, surface_training_loss

CELL = 16
SIDE = 8


class NativeHead(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.transport = mode != "direct"
        self.surface = mode in ("surface_soft_lpips", "surface_hard_lpips")
        self.hard_choice = mode == "surface_hard_lpips"
        self.stem = nn.Sequential(
            nn.Conv2d(24, 32, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.mid = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
        )
        self.low = nn.Sequential(
            nn.Conv2d(64, 96, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.SiLU(),
        )
        self.global_condition = nn.Sequential(
            nn.Linear(2048, 256), nn.SiLU(), nn.Linear(256, 96)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(104, 96, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.up4 = nn.Sequential(nn.Conv2d(160, 64, 3, padding=1), nn.SiLU())
        self.up2 = nn.Sequential(nn.Conv2d(96, 48, 3, padding=1), nn.SiLU())
        if mode == "frame_anchor_lpips":
            self.out = FrameAnchorReadout()
        else:
            self.out = nn.Sequential(
                nn.Conv2d(48 + 24, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 4 * (9 if self.transport else 3), 3, padding=1),
            )
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def up(v, skip):
        return torch.cat(
            (
                F.interpolate(
                    v, size=skip.shape[-2:], mode="bilinear", align_corners=False
                ),
                skip,
            ),
            dim=1,
        )

    def forward(self, earlier, coarse, packet, origin, stats, return_candidates=False):
        batch, _, _, h, w = earlier.shape
        # Age order is explicit. Input channels preserve each of the four available times.
        base = earlier[:, -1:]
        differences = torch.cat(((earlier - base) * 5, (coarse - base) * 5), dim=1)
        x = differences.flatten(1, 2).clone()
        x[:, 9:12] = (base[:, 0] - 0.5) * 2
        a = self.stem(x)
        b = self.mid(a)
        d = self.low(b)
        normalized = ((packet - stats["mean"]) / stats["std"]).clamp(-8, 8)
        d = d + self.global_condition(normalized)[:, :, None, None]
        grid_h, grid_w = d.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(grid_h, device=x.device),
            torch.arange(grid_w, device=x.device),
            indexing="ij",
        )
        native = torch.stack(((xx + 0.5) * w / grid_w, (yy + 0.5) * h / grid_h), -1)
        box = packet[:, :4] * 8
        uv = (native[None] + origin[:, None, None] - box[:, None, None, :2]) / (
            box[:, None, None, 2:] - box[:, None, None, :2]
        ).clamp_min(1)
        field = F.grid_sample(
            normalized[:, 8:].reshape(-1, 8, 15, 17),
            uv * 2 - 1,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        d = d + self.fuse(torch.cat((d, field), 1))
        b = self.up4(self.up(d, b))
        a = self.up2(self.up(b, a))
        out = self.out(self.up(a, x)).float().reshape(batch, 4, -1, h, w)
        if self.surface:
            delta, candidates = render_surface(out, earlier, coarse, self.hard_choice)
            return (delta, candidates) if return_candidates else delta
        delta = out[:, :, :3]
        if self.transport:
            yy, xx = torch.meshgrid(
                torch.arange(h, device=x.device),
                torch.arange(w, device=x.device),
                indexing="ij",
            )
            coords = torch.stack((xx, yy), -1)
            weights = out[:, :, 7:9].softmax(dim=2)
            for j in range(2):
                flow = (
                    32 * out[:, :, 3 + 2 * j : 5 + 2 * j].permute(0, 1, 3, 4, 2).tanh()
                )
                loc = (coords + flow + 0.5) * flow.new_tensor([2 / w, 2 / h]) - 1
                source = earlier[:, -(1 + j)].unsqueeze(1).expand(-1, 4, -1, -1, -1)
                warped = F.grid_sample(
                    source.flatten(0, 1).float(),
                    loc.flatten(0, 1),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                ).reshape_as(coarse)
                # At initialization both flows are zero, so the inherited base is recovered.
                delta = delta + weights[:, :, j : j + 1] * (warped - source)
        return delta


def rgb(dc, grid):
    return dc.codec.decode_blocks(grid[:, None])[0].float()


def apply_head(net, dc, hgrid, z, packet, origin, state, return_candidates=False):
    prev = rgb(dc, hgrid)
    coarse = rgb(dc, z)
    result = net(
        prev, coarse, packet, origin, state, return_candidates=return_candidates
    )
    if return_candidates:
        delta, candidates = result
    else:
        delta = result
    shape = delta.shape
    delta_grid = F.conv2d(delta.flatten(0, 1), dc.codec.basis, stride=16)
    delta_grid = delta_grid.reshape(shape[0], 1024, *delta_grid.shape[-2:]).permute(
        0, 2, 3, 1
    )
    reconstructed = z + delta_grid.float()
    return (reconstructed, candidates) if return_candidates else reconstructed


def crop_origins(c, ids, rng):
    mass = c.mass[ids].astype(np.float64).reshape(len(ids), 36, 64)
    top = []
    for img in mass:
        prob = img.ravel() ** 1.5 + 1e-10
        if rng.random() < 0.9:
            y, x = divmod(rng.choice(len(prob), p=prob / prob.sum()), 64)
        else:
            y, x = rng.integers(36), rng.integers(64)
        top.append(
            (
                np.clip(x - rng.integers(2, SIDE - 1), 0, 64 - SIDE),
                np.clip(y - rng.integers(2, SIDE - 1), 0, 36 - SIDE),
            )
        )
    return np.asarray(top)


@torch.inference_mode()
def prepare(a, c, prior, base):
    dest = a.data / "native-crops"
    dest.mkdir(exist_ok=True)
    dl = DataLoader(
        Segments(a.manifest, c.rows, a.shard, a.shards, dest),
        batch_size=None,
        num_workers=2,
        prefetch_factor=1,
        multiprocessing_context="spawn",
    )
    yy, xx = np.mgrid[:SIDE, :SIDE]
    rng = np.random.default_rng(7332 + a.shard)
    for record, start, raw in dl:
        row = c.rows[record]
        if start == 0:
            n = row["blocks"] - 1
            shapes = {
                "history": ((n, SIDE, SIDE, 1024), np.uint16),
                "coarse": ((n, SIDE, SIDE, 1024), np.uint16),
                "truth": ((n, 4, SIDE * 16, SIDE * 16, 3), np.uint8),
                "xy": ((n, 2), np.int16),
            }
            arrays = {
                k: np.lib.format.open_memmap(
                    dest / f"{record}-{k}.npy", mode="w+", dtype=dtype, shape=shape
                )
                for k, (shape, dtype) in shapes.items()
            }
        raw = raw.unflatten(0, (-1, 4))[1:].numpy()
        off = max(start - 1, 0)
        ids = row["offset"] + 1 + off + np.arange(len(raw))
        xy = crop_origins(c, ids, rng)
        cells = ((yy + xy[:, 1, None, None]) * 64 + xx + xy[:, 0, None, None]).reshape(
            len(ids), -1
        )
        hist = on_gpu(c.grids[ids[:, None] - 1, cells])
        code = on_gpu(c.codes[ids])
        region = prior.point_read(ids, cells, code)
        pos = torch.as_tensor(cells, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            pred = base.point_grid(
                torch.cat((hist, region), -1),
                pos,
                base.condition(code),
                projection_groups(cells),
            )
        ends = slice(off, off + len(ids))
        arrays["xy"][ends] = xy * 16
        arrays["history"][ends] = c.grids[ids[:, None] - 1, cells].reshape(
            -1, SIDE, SIDE, 1024
        )
        arrays["coarse"][ends] = (
            pred.reshape(-1, SIDE, SIDE, 1024)
            .bfloat16()
            .view(torch.uint16)
            .cpu()
            .numpy()
        )
        arrays["truth"][ends] = np.stack(
            [
                fr[:, y * 16 : (y + SIDE) * 16, x * 16 : (x + SIDE) * 16]
                for (x, y), fr in zip(xy, raw)
            ]
        )
        if off + len(ids) == n:
            del arrays
            (dest / f"record-{record}.json").write_text(json.dumps(row))
            print("prepared", record, n, flush=True)


class CropData:
    def __init__(self, c, folder):
        self.c = c
        self.tables = {k: [] for k in ("history", "coarse", "truth", "xy")}
        self.offsets = [0]
        self.ids = c.later({}, False)
        for i, row in enumerate(c.rows):
            assert json.loads((folder / f"record-{i}.json").read_text()) == row
            for k, v in self.tables.items():
                v.append(np.load(folder / f"{i}-{k}.npy", mmap_mode="r"))
            self.offsets.append(self.offsets[-1] + row["blocks"] - 1)
        self.offsets = np.array(self.offsets)

    def batch(self, idx):
        rec = np.searchsorted(self.offsets[1:], idx, side="right")
        loc = idx - self.offsets[rec]

        def values(k):
            return np.stack([self.tables[k][r][j] for r, j in zip(rec, loc)])

        h, z = (on_gpu(values(k)) for k in ("history", "coarse"))
        gt = (
            torch.as_tensor(values("truth"), device="cuda")
            .permute(0, 1, 4, 2, 3)
            .float()
            / 255
        )
        xy = torch.as_tensor(values("xy"), device="cuda").float()
        return h, z, gt, on_gpu(self.c.codes[self.ids[idx]]), xy


def train(a, c, dc, state):
    import swanlab

    data = CropData(c, a.data / "native-crops")
    torch.manual_seed(719)
    net = NativeHead(a.mode).cuda().train()
    perceptual = None
    if a.mode.endswith("_lpips"):
        from lpips import LPIPS

        if a.perceptual_cache:
            torch.hub.set_dir(str(a.perceptual_cache))
        perceptual = (
            LPIPS(net="squeeze", version="0.1", verbose=False)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=True)
    swanlab.init(
        project="shiyan-video",
        name=(
            f"native-rgb-{a.mode}-w{a.lpips_weight:g}"
            if perceptual is not None
            else f"native-rgb-{a.mode}"
        ),
        mode="online",
        on_online_error="raise",
        config=dict(
            blocks=len(data.ids),
            steps=a.steps,
            params=sum(p.numel() for p in net.parameters()),
            patch=SIDE * 16,
            lpips_weight=a.lpips_weight if perceptual is not None else 0,
        ),
    )
    rng = np.random.default_rng(7361)
    step = 0
    while step < a.steps:
        order = rng.permutation(len(data.ids))
        for start in range(0, len(order), a.batch):
            step += 1
            h, z, gt, packet, origin = data.batch(order[start : start + a.batch])
            with torch.autocast("cuda", torch.bfloat16):
                result = apply_head(
                    net, dc, h, z, packet, origin, state, return_candidates=net.surface
                )
                if net.surface:
                    out, candidates = result
                else:
                    out = result
                im = dc.decode(out).reshape_as(gt)
            center = (..., slice(16, -16), slice(16, -16))
            err = (im - gt)[center]
            mse = err.square().mean()
            loss = mse
            if perceptual is not None or a.mode == "transport_l1":
                loss = err.abs().mean()
            diagnostics = {}
            if perceptual is not None:
                image_features = perceptual(
                    im[center].flatten(0, 1), gt[center].flatten(0, 1), normalize=True
                ).mean()
                if step == 1 or step % 512 == 0:
                    readout = (
                        net.out.output
                        if isinstance(net.out, FrameAnchorReadout)
                        else net.out[-1]
                    ).weight
                    grad_l1 = torch.autograd.grad(loss, readout, retain_graph=True)[
                        0
                    ].flatten()
                    grad_lpips = torch.autograd.grad(
                        image_features, readout, retain_graph=True
                    )[0].flatten()
                    diagnostics = {
                        "train/pixel_l1": loss.item(),
                        "train/lpips": image_features.item(),
                        "train/readout_weighted_lpips_to_l1_grad": (
                            a.lpips_weight
                            * grad_lpips.norm()
                            / grad_l1.norm().clamp_min(1e-12)
                        ).item(),
                        "train/readout_grad_cosine": F.cosine_similarity(
                            grad_lpips, grad_l1, dim=0
                        ).item(),
                    }
                    print("gradient", step, json.dumps(diagnostics), flush=True)
                loss = loss + a.lpips_weight * image_features
            if net.surface:
                loss = loss + surface_training_loss(candidates, gt, center)
                if step % 64 == 0 or step == 1:
                    diagnostics["train/copied_fraction"] = (
                        (candidates[0][center] >= 0).float().mean().item()
                    )
            if a.mode == "transport_edge":
                loss = loss + 0.65 * (
                    err.diff(dim=-1).abs().mean() + err.diff(dim=-2).abs().mean()
                )
            lr = (
                0.0005
                * min(step / 100, 1)
                * (0.12 + 0.44 * (1 + math.cos(math.pi * step / a.steps)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            if step % 64 == 0 or step == 1:
                swanlab.log(
                    {
                        "train/rgb_mse": mse.item(),
                        "train/loss": loss.item(),
                        "train/lr": lr,
                        **diagnostics,
                    },
                    step=step,
                )
            if step % 512 == 0 or step == a.steps:
                torch.save(net.state_dict(), a.out / f"{a.mode}-{step}.pt")
                print("step", step, "mse", float(mse.detach()), flush=True)
            if step == a.steps:
                break
    swanlab.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train"))
    for k in ("root", "manifest", "data", "base", "state", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--mode",
        choices=(
            "direct",
            "transport",
            "transport_edge",
            "transport_l1",
            "transport_lpips",
            "frame_anchor_lpips",
            "surface_soft_lpips",
            "surface_hard_lpips",
        ),
        default="transport",
    )
    p.add_argument("--steps", type=int, default=3072)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lpips-weight", type=float, default=0.05)
    p.add_argument(
        "--perceptual-cache",
        type=Path,
        help="Torch Hub directory with official SqueezeNet 1.1 weights",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=3)
    a = p.parse_args()
    if not math.isfinite(a.lpips_weight) or a.lpips_weight < 0:
        p.error("--lpips-weight must be finite and nonnegative")
    torch.set_num_threads(1)
    c = Corpus(a.data / "grids")
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    if a.action == "prepare":
        prior = RegionalGrids(a.data / "region", dc, c.rows)
        prepare(a, c, prior, load_head(a.base))
    else:
        state = torch.load(a.state, weights_only=True, map_location="cuda")
        train(a, c, dc, state)


if __name__ == "__main__":
    main()
