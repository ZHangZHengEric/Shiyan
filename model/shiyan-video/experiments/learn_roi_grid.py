"""Jointly learn a continuous four-frame residual encoder and a native-cell visual synthesis head."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scale_local_projection import Corpus, build_evaluation, on_gpu, pooled
from score_sharp_packet import DisplayCodec, rgba
from score_grid_edges import scores as grid_errors


class ConvStage(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.35 * self.path(x)


class GridCodec(nn.Module):
    def __init__(self, channels, scale, warp=False):
        super().__init__()
        self.channels = channels
        self.register_buffer("scale", scale)
        self.analysis = nn.Sequential(
            nn.Linear(514, 128), nn.SiLU(), nn.Linear(128, 96)
        )
        self.reduce = nn.Sequential(
            ConvStage(96),
            nn.Conv2d(96, 96, 3, 2, 1),
            ConvStage(96),
            nn.Conv2d(96, channels, 1),
        )
        self.field = nn.Sequential(
            nn.Conv2d(channels, 128, 3, padding=1), ConvStage(128), ConvStage(128)
        )
        self.hist = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256))
        self.query = nn.Linear(128 + channels + 6, 256)
        self.mix = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 256)
        )
        self.output = nn.Linear(256, 256)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.motion = nn.Conv2d(128, 2, 3, padding=1) if warp else None
        if self.motion is not None:
            nn.init.zeros_(self.motion.weight)
            nn.init.zeros_(self.motion.bias)

    def encode(self, target, history, frac, header):
        b = len(target)
        cur = target.unflatten(-1, (4, 256))
        ref = history[..., None, :].expand_as(cur)
        x = torch.cat(
            ((cur - ref) / self.scale, ref, frac[:, :, None].expand(-1, -1, 4, -1)), -1
        )
        z = self.analysis(x).permute(0, 2, 3, 1).reshape(4 * b, 96, 30, 34)
        z = self.reduce(z).reshape(b, -1)
        return torch.cat((header, z), 1).bfloat16()

    def warp_delta(self, flow_field, xy, box, source, basis):
        b, p = xy.shape[:2]
        yy, xx = torch.meshgrid(
            torch.arange(16, device=xy.device),
            torch.arange(16, device=xy.device),
            indexing="ij",
        )
        pixel = xy[:, :, None, None] + torch.stack((xx, yy), -1) - 7.5
        uv = (pixel - box[:, None, None, None, :2]) / (
            box[:, 2:] - box[:, :2]
        ).clamp_min(1)[:, None, None, None]
        q = (
            (2 * uv - 1)[:, None]
            .expand(-1, 4, -1, -1, -1, -1)
            .reshape(b * 4, p * 16, 16, 2)
        )
        offset = (
            F.grid_sample(
                flow_field.float(), q, align_corners=False, padding_mode="border"
            )
            .reshape(b, 4, 2, p, 16, 16)
            .permute(0, 1, 3, 4, 5, 2)
        )
        warped = pixel[:, None] + 48 * offset.tanh()
        ref = F.conv_transpose2d(
            source.reshape(b, 36, 64, 256).permute(0, 3, 1, 2), basis, stride=16
        ).float()
        norm = xy.new_tensor([2 / 1024, 2 / 576])
        moved = F.grid_sample(
            ref,
            (warped * norm - 1).reshape(b, 4 * p * 16, 16, 2),
            align_corners=False,
            padding_mode="border",
        ).reshape(b, 3, 4, p, 16, 16)
        original = F.grid_sample(
            ref,
            (pixel * norm - 1).reshape(b, p * 16, 16, 2),
            align_corners=False,
            padding_mode="border",
        ).reshape(b, 3, 1, p, 16, 16)
        return F.linear(
            (moved - original).permute(0, 2, 3, 1, 4, 5).flatten(-3), basis.flatten(1)
        ).float()

    def decode(self, packet, previous, pos, dc_bias, source=None, basis=None):
        b = packet.shape[0]
        header = packet[:, :8].float()
        box = header[:, :4] * 8
        code = packet[:, 8:].reshape(b * 4, self.channels, 15, 17).float()
        hidden_field = self.field(code)
        field = torch.cat((hidden_field, code), 1)
        xy = torch.stack((pos % 64, pos // 64), -1).float() * 16 + 8
        extent = (box[:, 2:] - box[:, :2]).clamp_min(1)
        uv = (xy - box[:, None, :2]) / extent[:, None]
        points = (uv * 2 - 1)[:, None].expand(-1, 4, -1, -1).flatten(0, 1)
        local = (
            F.grid_sample(
                field.float(),
                points[:, :, None],
                align_corners=False,
                padding_mode="border",
            )[:, :, :, 0]
            .transpose(1, 2)
            .reshape(b, 4, pos.shape[1], -1)
        )
        phase = uv * uv.new_tensor([17 * 2 * math.pi, 15 * 2 * math.pi])
        geometry = torch.cat((uv.clamp(-1, 2), phase.sin(), phase.cos()), -1)
        query = self.query(
            torch.cat((local, geometry[:, None].expand(-1, 4, -1, -1)), -1)
        )
        x = query + self.hist(previous)[:, None]
        texture = self.output(x + self.mix(x)).float() * self.scale
        if self.motion is not None:
            flow_field = self.motion(hidden_field).float() + 0.08 * code[:, :2]
            texture = texture + self.warp_delta(flow_field, xy, box, source, basis)
        # Boundaries intersecting a codec cell still receive a learned correction.
        inside = ((xy + 8 > box[:, None, :2]) & (xy - 8 < box[:, None, 2:])).all(-1)
        outside = header[:, 4:8, None, None] * dc_bias
        delta = torch.where(inside[:, None, :, None], texture, outside)
        return (previous[:, None, :, -256:] + delta).transpose(1, 2).flatten(-2)


class Inputs:
    def __init__(self, corpus):
        self.c = corpus
        self.header = (
            torch.from_numpy(np.array(corpus.codes[:, :8]))
            .view(torch.bfloat16)
            .float()
            .numpy()
        )
        yy, xx = np.meshgrid(
            (np.arange(30) + 0.5) / 30, (np.arange(34) + 0.5) / 34, indexing="ij"
        )
        self.anchors = np.stack((xx, yy), -1).reshape(1, -1, 2).astype("f")

    def encode(self, net, blocks):
        hdr = self.header[blocks]
        bounds = hdr[:, :4] * 8
        xy = (
            bounds[:, None, :2]
            + (bounds[:, 2:] - bounds[:, :2])[:, None] * self.anchors
        ) / 16
        cell = np.floor(xy).astype("i4")
        idx = cell[:, :, 1].clip(0, 35) * 64 + cell[:, :, 0].clip(0, 63)
        current = on_gpu(self.c.grids[blocks[:, None], idx])
        history = on_gpu(self.c.grids[blocks[:, None] - 1, idx, -256:])
        frac = torch.as_tensor(xy - cell.astype("f") - 0.5, device="cuda")
        return net.encode(current, history, frac, torch.as_tensor(hdr, device="cuda"))

    def history(self, blocks, pos):
        return on_gpu(self.c.grids[blocks[:, None] - 1, pos])


@torch.inference_mode()
def evaluate(model, inp, items, dc, bias, out):
    scores = {}
    for i, (s, blocks, grids, _, gt, audit) in enumerate(items):
        sq = base = full = 0.0
        n = 0
        panels = []
        refs = []
        truth = []
        x, y, r, b = s["relative_box"]
        sy = slice(round(y * 576), round(b * 576))
        sx = slice(round(x * 1024), round(r * 1024))
        pos = torch.arange(2304, device="cuda")[None]
        for j, block in enumerate(blocks):
            with torch.autocast("cuda", torch.bfloat16):
                packet = inp.encode(model, blocks[j : j + 1])
                pred = model.decode(
                    packet,
                    grids[j : j + 1].reshape(1, 2304, 1024),
                    pos,
                    bias,
                    grids[j : j + 1, ..., -256:],
                    dc.codec.basis,
                ).reshape(1, 36, 64, 1024)
            im = dc.decode(pred)
            ref = dc.decode(grids[j + 1 : j + 2])
            t = gt[j].cuda().float() / 255
            mask = (t.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            err = (im - t).square().mean(1)
            sq += err[1:, sy, sx][mask].double().sum().item()
            n += int(mask.sum())
            base += (ref - t).square().mean(1)[1:, sy, sx][mask].double().sum().item()
            full += err.double().mean().item()
            panels.append(rgba(im)[:, sy, sx])
            refs.append(rgba(ref)[:, sy, sx])
            truth.append(rgba(t)[:, sy, sx])
        frames = np.concatenate(panels)
        original = np.concatenate(truth)
        scores[str(i)] = dict(
            pixels=n,
            sse=sq,
            codec_sse=base,
            moving_db=-10 * math.log10(sq / n),
            codec_db=-10 * math.log10(base / n),
            full_db=-10 * math.log10(full / len(blocks)),
            **grid_errors(original, frames, (sx.start, sy.start), 16),
        )
        np.savez_compressed(
            out / f"clip-{i}.npz",
            frames=frames,
            codec=np.concatenate(refs),
            original=original,
        )
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--channels",
        type=int,
        default=2,
        help="Continuous features per anchor per frame.",
    )
    p.add_argument("--steps", type=int, default=6144)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument(
        "--warp",
        action="store_true",
        help="Learn a continuous displacement field for native previous-frame texture.",
    )
    a = p.parse_args()
    a.out.mkdir()
    torch.manual_seed(1027)
    torch.set_num_threads(1)
    rng = np.random.default_rng(527)
    c = Corpus(a.data)
    inp = Inputs(c)
    samples, fixed = build_evaluation(a.root, c)
    all_ids = c.later(fixed, False)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    bias = dc.codec.basis.sum((1, 2, 3))
    ss = torch.zeros(256, device="cuda")
    count = 0
    for ids in np.array_split(all_ids, 128):
        pos = rng.choice(2304, 16, replace=False)
        hist, target = c.coefficients(ids, pos)
        residual = target.unflatten(-1, (4, 256)) - hist[..., None, -256:]
        ss += residual.square().sum((0, 1, 2))
        count += residual.numel() // 256
    model = GridCodec(a.channels, (ss / count).clamp_min(1e-6).sqrt(), a.warp).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, fused=True)
    wire = 8 + 4 * 255 * a.channels
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name=f"train-native-roi-code-{wire}" + ("-warp" if a.warp else ""),
        mode="online",
        on_online_error="raise",
        config=dict(
            block_values=wire,
            later_blocks=len(all_ids),
            steps=a.steps,
            batch=a.batch,
            trained_encoder=True,
            query_cells=128,
        ),
    )
    batches = []
    processed = 0
    checks = {}
    for step in range(1, a.steps + 1):
        if not batches:
            order = rng.permutation(all_ids)
            batches = list(np.split(order, np.arange(a.batch, len(order), a.batch)))[
                ::-1
            ]
        ids = batches.pop()
        pos = []
        for block in ids:
            m = c.mass[block].astype("d") + 0.00001
            pcell = 0.15 / len(m) + 0.85 * m / m.sum()
            pos.append(rng.choice(2304, 128, replace=False, p=pcell))
        pos = np.stack(pos)
        history = inp.history(ids, pos)
        target = on_gpu(c.grids[ids[:, None], pos])
        with torch.autocast("cuda", torch.bfloat16):
            packet = inp.encode(model, ids)
            source = on_gpu(c.grids[ids - 1, :, -256:]) if a.warp else None
            pred = model.decode(
                packet,
                history,
                torch.as_tensor(pos, device="cuda"),
                bias,
                source,
                dc.codec.basis,
            )
        assert packet.shape == (len(ids), wire) and packet.dtype == torch.bfloat16
        loss = (
            ((pred - target).unflatten(-1, (4, 256)) / model.scale.sqrt())
            .square()
            .mean()
        )
        lr = (
            0.0008
            * min(1, step / 80)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        processed += len(ids)
        if step % 64 == 0:
            swanlab.log(
                {
                    "train/loss": loss.item(),
                    "train/lr": lr,
                    "train/epoch": processed / len(all_ids),
                },
                step=step,
            )
        if step in (256, 1024, 3072, a.steps):
            folder = a.out / f"step-{step}"
            folder.mkdir()
            scores = evaluate(model, inp, samples, dc, bias, folder)
            checks[str(step)] = dict(
                pooled_db=pooled(scores),
                scores=scores,
                blocks_processed=processed,
                epoch=processed / len(all_ids),
                packet_values=wire,
            )
            (a.out / "scores.json").write_text(json.dumps(checks))
            torch.save(
                dict(
                    model=model.state_dict(),
                    channels=a.channels,
                    warp=a.warp,
                    step=step,
                ),
                a.out / "weights.tmp",
            )
            (a.out / "weights.tmp").replace(a.out / "weights.pt")
            swanlab.log({"train/hand_motion_psnr": pooled(scores)}, step=step)
            print(step, processed / len(all_ids), pooled(scores), flush=True)
    swanlab.finish()


if __name__ == "__main__":
    main()
