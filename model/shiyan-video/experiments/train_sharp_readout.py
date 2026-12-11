"""Conditional reconstruction residual from a single transmitted motion packet and decoded history.

Training crops use raw targets for supervision. At evaluation every pixel is synthesized from the same
conditions as inference. The shared spatial prior (optional) has no clip, block or frame index.
"""

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nn = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.35 * self.nn(x)


class Readout(nn.Module):
    def __init__(self, w=48, prior=True):
        super().__init__()
        self.w = w
        self.prior = prior
        self.embed = nn.Sequential(
            nn.LayerNorm(2048), nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 256)
        )
        self.global_context = nn.Sequential(
            nn.Conv2d(48, 64, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, 2, 1),
            nn.SiLU(),
            Block(96),
        )
        self.ctx_out = nn.Linear(96 + 256, 48)
        self.global_map = nn.Linear(256, 8 * 6 * 32)
        self.shared = (
            nn.Parameter(torch.randn(1, 24, 72, 128) * 0.03) if prior else None
        )
        self.high = nn.Sequential(
            nn.Conv2d(48 + 2 + (24 if prior else 0), w, 3, padding=1), Block(w)
        )
        self.mid = nn.Sequential(nn.Conv2d(w, w * 2, 3, 2, 1), Block(w * 2))
        self.low = nn.Sequential(nn.Conv2d(w * 2, w * 3, 3, 2, 1), Block(w * 3))
        self.fuse = nn.Sequential(
            nn.Conv2d(w * 3 + 96 + 32 + 48, w * 3, 1), Block(w * 3), Block(w * 3)
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(w * 2 + w * 3, w * 2, 3, padding=1), Block(w * 2)
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(w + w * 2, w, 3, padding=1),
            Block(w),
            nn.Conv2d(w, 12, 3, padding=1),
        )
        nn.init.zeros_(self.up2[-1].weight)
        nn.init.zeros_(self.up2[-1].bias)

    @staticmethod
    def sample(x, coords):
        return F.grid_sample(
            x.float(),
            coords.permute(0, 2, 3, 1).float(),
            align_corners=False,
            padding_mode="border",
        )

    def forward(self, x, thumb, code, coords):
        code = self.embed(code.float())
        scene = self.global_context(thumb)
        cond = self.ctx_out(torch.cat((scene.mean((-2, -1)), code), 1))[
            :, :, None, None
        ]
        gen = self.global_map(code).reshape(-1, 32, 6, 8)
        prior = (
            [self.sample(self.shared.expand(len(x), -1, -1, -1), coords)]
            if self.prior
            else []
        )
        h = self.high(torch.cat([x, coords, *prior], 1))
        m = self.mid(h)
        low_resolution = self.low(m)
        uv = F.interpolate(
            coords, size=low_resolution.shape[-2:], mode="bilinear", align_corners=False
        )
        low_resolution = self.fuse(
            torch.cat(
                (
                    low_resolution,
                    self.sample(scene, uv),
                    self.sample(gen, uv),
                    cond.expand(-1, -1, *uv.shape[-2:]),
                ),
                1,
            )
        )
        m = self.up1(
            torch.cat(
                (
                    m,
                    F.interpolate(
                        low_resolution,
                        size=m.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                ),
                1,
            )
        )
        return self.up2(
            torch.cat(
                (
                    h,
                    F.interpolate(
                        m, size=h.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )


class Clip:
    def __init__(self, path):
        self.spec = json.loads((path / "spec.json").read_text())
        self.codes = torch.from_numpy(np.load(path / "code.npy")).cuda()

        def load(key):
            return (
                torch.from_numpy(np.load(path / (key + ".npy")))
                .permute(0, 1, 4, 2, 3)
                .contiguous()
                .cuda()
            )

        self.target = load("target")
        self.cond = torch.cat(
            [load(k) for k in ("held", "motion", "coarse", "head")], dim=1
        ).flatten(1, 2)
        self.n, self.c, self.h, self.w = self.cond.shape
        self.thumb = torch.stack(
            [
                F.interpolate(v[None].float() / 255 - 0.5, size=(48, 80), mode="area")[
                    0
                ]
                for v in self.cond
            ]
        )
        self.xy = grid(self.h, self.w)
        self.weights = []
        for z in self.target:
            d = (z[1:].float() - z[:-1].float()).abs().mean((0, 1))[None, None] / 255
            self.weights.append(F.avg_pool2d(d, 16, 16)[0, 0].cpu().numpy())

    def box(self):
        x, y, r, b = self.spec["relative_box"]
        return (
            slice(round(y * self.h), round(b * self.h)),
            slice(round(x * self.w), round(r * self.w)),
        )


def grid(h, w):
    y, x = torch.meshgrid(
        torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij"
    )
    return torch.stack(((x + 0.5) * (2 / w) - 1, (y + 0.5) * (2 / h) - 1), 0).float()


def training_crop(c, idx, size, rng):
    w = c.weights[idx]
    if rng.random() < 0.8:
        mass = np.maximum(w - 0.001, 0) ** 1.2 + 1e-12
        v = rng.choice(
            w.size,
            p=(mass / mass.sum(dtype="f8")).ravel().astype("f8")
            / (mass / mass.sum(dtype="f8")).sum(dtype="f8"),
        )
        y, x = divmod(v, w.shape[1])
        y = y * 16 - size // 2 + rng.integers(-size // 4, size // 4 + 1)
        x = x * 16 - size // 2 + rng.integers(-size // 4, size // 4 + 1)
    else:
        y = rng.integers(0, c.h - size + 1)
        x = rng.integers(0, c.w - size + 1)
    y = int(np.clip(y // 16 * 16, 0, c.h - size))
    x = int(np.clip(x // 16 * 16, 0, c.w - size))
    sl = (slice(y, y + size), slice(x, x + size))
    return (
        c.cond[idx, :, sl[0], sl[1]],
        c.target[idx, :, :, sl[0], sl[1]],
        c.thumb[idx],
        c.codes[idx],
        c.xy[:, sl[0], sl[1]],
    )


def predict(net, x, thumb, code, xy):
    baseline = x[:, -12:].reshape(len(x), 4, 3, *x.shape[-2:]).float() / 255
    with torch.autocast("cuda", torch.bfloat16):
        d = net(x.float() / 255 - 0.5, thumb, code, xy)
    return baseline + d.float().reshape_as(baseline)


def starts(n, side):
    return sorted({*range(0, n - side + 1, max(1, side // 2)), n - side})


@torch.no_grad()
def frame(net, c, j, side):
    if not side:
        return predict(
            net, c.cond[j : j + 1], c.thumb[j : j + 1], c.codes[j : j + 1], c.xy[None]
        )[0]
    side = min(side, c.h, c.w)
    hw = starts(c.h, side)
    ww = starts(c.w, side)
    regions = [(y, x) for y in hw for x in ww]
    accum = c.xy.new_zeros((4, 3, c.h, c.w))
    den = c.xy.new_zeros((c.h, c.w))
    win = torch.hann_window(side, periodic=False, device=c.xy.device).clamp_min(0.025)
    weights = win[:, None] * win[None, :]
    for offset in range(0, len(regions), 12):
        group = regions[offset : offset + 12]
        inputs = torch.stack(
            [c.cond[j, :, y : y + side, x : x + side] for y, x in group]
        )
        uv = torch.stack([c.xy[:, y : y + side, x : x + side] for y, x in group])
        images = predict(
            net,
            inputs,
            c.thumb[j : j + 1].expand(len(group), -1, -1, -1),
            c.codes[j : j + 1].expand(len(group), -1),
            uv,
        )
        for (y, x), im in zip(group, images):
            accum[:, :, y : y + side, x : x + side] += weights * im
            den[y : y + side, x : x + side] += weights
    return accum / den


def eval_clip(net, c, codec, out, side):
    us = []
    sq_motion = 0.0
    cnt = 0
    full = 0.0
    hand = 0.0
    sy, sx = c.box()
    with torch.inference_mode():
        for j in range(c.n):
            rgb = frame(net, c, j, side)
            # Preserve the frozen spatial-codec representation and apply the same display decoder.
            z = codec.codec.encode_blocks(rgb[None])[0][0]
            rgb = codec.decode(z)
            gt = c.target[j].float() / 255
            m = (gt.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            err = (rgb - gt).square().mean(1)
            sq_motion += err[1:, sy, sx][m].double().sum().item()
            cnt += m.sum().item()
            full += err.mean().item()
            hand += err[:, sy, sx].mean().item()
            us.append(
                rgb[:, :, sy, sx]
                .clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
    np.savez_compressed(out, frames=np.concatenate(us))
    return dict(
        hand_motion=-10 * math.log10(sq_motion / cnt),
        full=-10 * math.log10(full / c.n),
        hand=-10 * math.log10(hand / c.n),
        pixels=cnt,
    )


def main():
    from score_sharp_packet import DisplayCodec

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=int, nargs="+", default=[0])
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--batch", type=int, default=7)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument(
        "--eval-whole-frame",
        action="store_true",
        help="Use whole-frame GroupNorm for the spatial-statistics control.",
    )
    p.add_argument("--no-prior", action="store_true")
    p.add_argument("--uniform-loss", action="store_true")
    p.add_argument("--init", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(157)
    rng = np.random.default_rng(7521)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    codec = DisplayCodec(a.root.resolve().parent / "cache/decoder.pt", "cuda")
    clips = [Clip(a.root / f"train{i}") for i in range(3)]
    net = Readout(a.width, not a.no_prior).cuda().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    optim = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=True)
    print(
        json.dumps(
            dict(
                args={k: str(v) for k, v in vars(a).items()},
                parameters=sum(p.numel() for p in net.parameters()),
            )
        ),
        flush=True,
    )
    start = time.perf_counter()
    for step in range(1, a.steps + 1):
        net.train()
        samples = []
        for _ in range(a.batch):
            c = clips[int(rng.choice(a.train))]
            j = rng.integers(c.n)
            samples.append(training_crop(c, j, a.crop, rng))
        x, gt, thumb, code, xy = [torch.stack(s) for s in zip(*samples)]
        gt = gt.float() / 255
        rgb = predict(net, x, thumb, code, xy)
        err = (rgb - gt).square().mean(2)
        d = gt.mean(2).diff(dim=1).abs()
        weight = (d >= 5 / 255).float()
        motion_loss = (err[:, 1:] * weight).sum() / weight.sum().clamp_min(1)
        loss = err.mean() if a.uniform_loss else err.mean() + 0.8 * motion_loss
        lr = (
            0.00045
            * min(1, step / 32)
            * (
                0.12
                + 0.88
                * (1 + math.cos(math.pi * max(0, step - 32) / max(1, a.steps - 32)))
                / 2
            )
        )
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        if step % 16 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=loss.item(),
                        moving_mse=motion_loss.item(),
                        lr=lr,
                        elapsed=time.perf_counter() - start,
                    )
                ),
                flush=True,
            )
        if step in (128, 512, a.steps):
            net.eval()
            result = {
                str(i): eval_clip(
                    net,
                    c,
                    codec,
                    a.out / f"s{step}-clip{i}.npz",
                    0 if a.eval_whole_frame else a.crop,
                )
                for i, c in enumerate(clips)
            }
            print(json.dumps(dict(step=step, scores=result)), flush=True)
            (a.out / f"s{step}.json").write_text(json.dumps(result))
            torch.save(net.state_dict(), a.out / f"s{step}.pt")


if __name__ == "__main__":
    main()
