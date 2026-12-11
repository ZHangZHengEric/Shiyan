"""Direct native-pixel visual head conditioned on the existing single 2048-BF16 region code."""

import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from region_codec import RegionCodec
from train_region_codec import prep_eval, transmit
from score_sharp_packet import DisplayCodec, rgba

RADIUS = 24


class ConvBlock(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.25 * self.path(x)


class NativeHead(nn.Module):
    def __init__(self, warp):
        super().__init__()
        self.warp = warp
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 64, 3, padding=1), nn.SiLU(), ConvBlock(64), ConvBlock(64)
        )
        self.global_code = nn.Sequential(
            nn.LayerNorm(2048), nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 192)
        )
        self.high = nn.Sequential(
            nn.Conv2d(12, 48, 5, padding=2), nn.SiLU(), ConvBlock(48)
        )
        self.mid = nn.Sequential(
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(), ConvBlock(64)
        )
        self.low = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(), ConvBlock(96)
        )
        self.mix = nn.Sequential(
            nn.Conv2d(96 + 64 + 28, 96, 1),
            nn.SiLU(),
            ConvBlock(96),
            ConvBlock(96, 2),
            ConvBlock(96),
        )
        self.upmid = nn.Sequential(
            nn.Conv2d(96 + 64, 64, 3, padding=1), nn.SiLU(), ConvBlock(64)
        )
        self.final = nn.Sequential(
            nn.Conv2d(48 + 64, 48, 3, padding=1),
            nn.SiLU(),
            ConvBlock(48),
            nn.Conv2d(48, 4 * 8, 3, padding=1),
        )
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)
        self.register_buffer(
            "bands", 2 ** torch.arange(7).float() * math.pi, persistent=False
        )

    def forward(self, history, token, origin, extent):
        # Encoder supplies only the serialized block code. Native reference pixels are shared history.
        batch = history.shape[0]
        center = history[:, :, RADIUS:-RADIUS, RADIUS:-RADIUS]
        h, w = center.shape[-2:]
        ref = history.unflatten(1, (4, 3))
        a = self.high(center - 0.5)
        b = self.mid(a)
        c = self.low(b)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=c.device),
            torch.arange(w, device=c.device),
            indexing="ij",
        )
        xy = torch.stack((xx, yy), -1).float() + 0.5
        q = (
            F.interpolate(
                xy.permute(2, 0, 1)[None],
                size=c.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            + origin[:, None, None]
        )
        uv = (q - 8 * token[:, :2, None, None].permute(0, 2, 3, 1)) / (
            8 * (token[:, 2:4] - token[:, :2])
        ).clamp_min(1)[:, None, None] * 2 - 1
        z = self.spatial(token[:, 8:].reshape(batch, 8, 15, 17))
        loc = F.grid_sample(z.float(), uv, align_corners=False, padding_mode="border")
        phases = (q / extent[:, None, None, :])[..., None] * self.bands
        pos = (
            torch.cat((phases.sin(), phases.cos()), -1).flatten(-2).permute(0, 3, 1, 2)
        )
        scale, offset = self.global_code(token).chunk(2, 1)
        low = (
            self.mix(torch.cat((c, loc, pos), 1)) * (1 + scale[:, :, None, None])
            + offset[:, :, None, None]
        )
        mid = self.upmid(
            torch.cat(
                (
                    F.interpolate(
                        low, size=b.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    b,
                ),
                1,
            )
        )
        pred = (
            self.final(
                torch.cat(
                    (
                        F.interpolate(
                            mid, size=a.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        a,
                    ),
                    1,
                )
            )
            .float()
            .reshape(batch, 4, 8, h, w)
        )
        if self.warp:
            samples = []
            for ref_index, channels in [(-1, slice(0, 2)), (-3, slice(2, 4))]:
                coords = (
                    xy
                    + RADIUS
                    + RADIUS * pred[:, :, channels].tanh().permute(0, 1, 3, 4, 2)
                )
                coords = (
                    coords
                    * coords.new_tensor([2 / (w + 2 * RADIUS), 2 / (h + 2 * RADIUS)])
                    - 1
                )
                src = ref[:, ref_index]
                val = F.grid_sample(
                    src,
                    coords.reshape(batch, 4 * h, w, 2),
                    align_corners=False,
                    padding_mode="border",
                )
                samples.append(val.reshape(batch, 3, 4, h, w).transpose(1, 2))
            base = torch.lerp(samples[0], samples[1], (pred[:, :, 4:5] - 3).sigmoid())
        else:
            base = center[:, -3:, None].transpose(1, 2)
        return base + pred[:, :, 5:]


def samples(cache, indices, dc, encoder):
    clips = []
    for i in indices:
        spec, items = prep_eval(cache, i, dc)
        rows = []
        for hist, gt, _, _ in items:
            raw = transmit(encoder, hist, gt)
            assert len(raw) == 4096
            code = (
                torch.from_numpy(np.frombuffer(raw, "<u2").copy())
                .cuda()
                .view(torch.bfloat16)
                .float()
            )
            prev = (
                torch.as_tensor(hist, device="cuda")
                .permute(0, 3, 1, 2)
                .reshape(12, *hist.shape[1:3])
            )
            prev = F.pad(prev[None], (RADIUS,) * 4, mode="replicate")[0]
            truth = torch.as_tensor(gt, device="cuda").permute(0, 3, 1, 2).contiguous()
            motion = (truth[1:].float() - truth[:-1].float()).abs().mean((0, 1))
            mass = F.avg_pool2d(motion[None, None], 16, 16)[0, 0].cpu().numpy()
            mass = (np.maximum(mass.astype("d") - 1, 0) + 0.01) ** 1.2
            rows.append((prev, truth, code, mass / mass.sum()))
        clips.append((spec, rows))
    return clips


@torch.no_grad()
def evaluate(net, dc, clips, out):
    results = {}
    for i, (spec, rows) in enumerate(clips):
        sse = full = n = 0
        panels = []
        for prev, gt, token, _ in rows:
            h, w = gt.shape[-2:]
            xy = token.new_zeros(1, 2)
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(
                    prev[None].float() / 255,
                    token[None],
                    xy,
                    token.new_tensor([[w, h]]),
                )[0]
            im = dc.decode(dc.codec.encode_blocks(pred[None])[0][0])
            truth = gt.float() / 255
            x, y, r, b = spec["relative_box"]
            sy = slice(round(y * h), round(b * h))
            sx = slice(round(x * w), round(r * w))
            m = (truth.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            n += int(m.sum())
            err = (im - truth).square().mean(1)
            sse += err[1:, sy, sx][m].sum(dtype=torch.float64).item()
            full += err.double().mean().item()
            panels.append(rgba(im)[:, sy, sx])
        results[str(i)] = dict(
            moving_db=-10 * np.log10(sse / n),
            pixels=n,
            full_db=-10 * np.log10(full / len(rows)),
        )
        np.savez_compressed(out / f"clip-{i}.npz", frames=np.concatenate(panels))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--warp", action="store_true")
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--init", type=Path)
    a = p.parse_args()
    a.out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(1217)
    rng = np.random.default_rng(1217)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name="native-code-to-pixels-" + ("warp" if a.warp else "copy"),
        mode="online",
        public=False,
        on_online_error="raise",
        config={
            "steps": a.steps,
            "train_blocks": 51,
            "code_dim": 2048,
            "history": "real",
            "warp": a.warp,
        },
    )
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    en = RegionCodec().cuda().eval()
    en.load_state_dict(
        torch.load(a.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    with torch.no_grad():
        train = samples(a.root.parent / "cache", range(3), dc, en)
    rows = [v for _, rr in train for v in rr]
    size = 112
    net = NativeHead(a.warp).cuda().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, fused=True)
    for step in range(1, a.steps + 1):
        data = []
        for _ in range(a.batch):
            prev, gt, token, mass = rows[rng.integers(len(rows))]
            h, w = gt.shape[-2:]
            y, x = divmod(int(rng.choice(mass.size, p=mass.ravel())), mass.shape[1])
            y = (
                int(np.clip(16 * y - 48 + rng.integers(-16, 17), 0, h - size))
                // 16
                * 16
            )
            x = (
                int(np.clip(16 * x - 48 + rng.integers(-16, 17), 0, w - size))
                // 16
                * 16
            )
            data.append(
                (
                    prev[:, y : y + size + 2 * RADIUS, x : x + size + 2 * RADIUS],
                    gt[:, :, y : y + size, x : x + size],
                    token,
                    token.new_tensor((x, y)),
                    token.new_tensor((w, h)),
                )
            )
        prev, gt, token, xy, extent = map(torch.stack, zip(*data))
        truth = gt.float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            pred = net(prev.float() / 255, token, xy, extent)
        # Keep the same frozen display codec inside the differentiable training objective.
        grid = dc.codec.encode_blocks(
            pred.flatten(0, 1).reshape(len(data), 4, 3, size, size)
        )[0][:, 0]
        rgb = dc.decode(grid).reshape_as(pred)
        err = (rgb - truth).square().mean(2)[..., 8:-8, 8:-8]
        m = (truth.mean(2).diff(dim=1).abs() >= 5 / 255)[..., 8:-8, 8:-8]
        loss = err.mean() + 0.8 * (err[:, 1:] * m).sum() / m.sum().clamp_min(1)
        lr = (
            0.0004
            * min(1, step / 50)
            * (0.08 + 0.46 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 32 == 0:
            swanlab.log({"train/loss": loss.item(), "train/lr": lr}, step=step)
            if step % 256 == 0:
                print(step, loss.item(), flush=True)
    torch.save(net.state_dict(), a.out / "weights.pt")
    net.eval()
    scores = {"train": evaluate(net, dc, train, a.out)}
    del rows, train
    with torch.no_grad():
        dev = samples(a.root / "eval-cache", range(3, 7), dc, en)
    dest = a.out / "dev"
    dest.mkdir()
    scores["dev"] = evaluate(net, dc, dev, dest)
    (a.out / "scores.json").write_text(json.dumps(scores))
    print(scores, flush=True)
    swanlab.log(
        {
            f"{s}/clip{k}_motion_psnr": row["moving_db"]
            for s, group in scores.items()
            for k, row in group.items()
        },
        step=a.steps,
    )
    swanlab.finish()


if __name__ == "__main__":
    main()
