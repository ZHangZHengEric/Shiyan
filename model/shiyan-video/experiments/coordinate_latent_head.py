"""Learn each frozen spatial-codec cell from history, position and one compressed block condition."""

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
from train_region_codec import transmit
from score_sharp_packet import DisplayCodec, rgba


class CellHead(nn.Module):
    def __init__(self, gh, gw, width=512):
        super().__init__()
        self.condition = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, width),
            nn.SiLU(),
            nn.Linear(width, width * 2),
        )
        self.history = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.position = nn.Parameter(torch.randn(gh * gw, 192) * 0.03)
        self.where = nn.Linear(192, width)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(4)
        )
        self.out = nn.Linear(width, 1024)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, history, pos, conditions):
        scale, shift = conditions.chunk(2, -1)
        x = (self.where(self.position[pos]) + self.history(history)) * (
            1 + scale
        ) + shift
        for layer in self.layers:
            x = x + 0.5 * layer(x)
        return (
            history.reshape(-1, 4, 256)[:, -1:].expand(-1, 4, -1).reshape_as(history)
            + self.out(x).float()
        )


@torch.no_grad()
def collect(cache, indices, dc, en):
    items = []
    specs = []
    for i in indices:
        c = torch.load(cache / f"clip-{i}.pt", weights_only=True, map_location="cpu")
        gt = c["target"].unflatten(0, (-1, 4))
        z = c["truth"].cuda().float()
        for j in range(1, len(z)):
            hist = rgba(dc.decode(z[j - 1 : j], False))
            source = gt[j].permute(0, 2, 3, 1).numpy()
            packet = transmit(en, hist, source)
            token = (
                torch.from_numpy(np.frombuffer(packet, "<u2").copy())
                .cuda()
                .view(torch.bfloat16)
                .float()
            )
            t = gt[j].cuda().float() / 255
            motion = t.mean(1).diff(dim=0).abs()
            mass = F.avg_pool2d(motion.mean(0)[None, None], 16, 16)[0, 0]
            items.append((token, z[j - 1], z[j], gt[j], mass))
        specs.append(c["spec"])
    return items, specs


@torch.no_grad()
def evaluate(head, items, specs, dc, out):
    scores = {}
    for i, s in enumerate(specs):
        sse = full = n = 0
        imgs = []
        for code, hist, truth, gt, _ in items[17 * i : 17 * (i + 1)]:
            gh, gw, _ = hist.shape
            ids = torch.arange(gh * gw, device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                pred = head(
                    hist.flatten(0, 1), ids, head.condition(code[None])
                ).reshape_as(hist)
            im = dc.decode(pred[None])
            t = gt.cuda().float() / 255
            h, w = t.shape[-2:]
            x, y, r, b = s["relative_box"]
            sy = slice(round(y * h), round(b * h))
            sx = slice(round(x * w), round(r * w))
            mask = (t.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            e = (im - t).square().mean(1)
            sse += e[1:, sy, sx][mask].double().sum().item()
            n += int(mask.sum())
            full += e.double().mean().item()
            imgs.append(rgba(im)[:, sy, sx])
        scores[str(i)] = dict(
            moving_db=-10 * np.log10(sse / n),
            pixels=n,
            full_db=-10 * np.log10(full / 17),
        )
        np.savez_compressed(out / f"clip-{i}.npz", frames=np.concatenate(imgs))
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--cells", type=int, default=1536)
    p.add_argument("--init", type=Path)
    a = p.parse_args()
    a.out.mkdir()
    torch.manual_seed(302)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name="2048-to-native-latent-cells",
        mode="online",
        public=False,
        on_online_error="raise",
        config={
            "train_blocks": 51,
            "steps": a.steps,
            "sampled_native_cells": a.cells,
            "objective": "MSE against true frozen codec grid",
        },
    )
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    en = RegionCodec().cuda().eval()
    en.load_state_dict(
        torch.load(a.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    train, specs = collect(a.root.parent / "cache", range(3), dc, en)
    gh, gw = train[0][1].shape[:2]
    head = CellHead(gh, gw).cuda()
    if a.init:
        head.load_state_dict(torch.load(a.init, weights_only=True))
    codes = torch.stack([t[0] for t in train])
    hist = torch.stack([t[1] for t in train]).reshape(-1, 1024)
    truth = torch.stack([t[2] for t in train]).reshape_as(hist)
    mass = torch.stack([t[4] for t in train]).flatten().clamp_min(0).pow(1.15)
    mass = 0.8 * mass / mass.sum() + 0.2 / mass.numel()
    cdf = mass.cumsum(0)
    cdf[-1] = 1
    opt = torch.optim.AdamW(head.parameters(), lr=0.0008, fused=True)
    for step in range(1, a.steps + 1):
        ids = torch.searchsorted(cdf, torch.rand(a.cells, device="cuda"))
        clip, cell = ids // (gh * gw), ids % (gh * gw)
        with torch.autocast("cuda", torch.bfloat16):
            pred = head(hist[ids], cell, head.condition(codes)[clip])
        # The codec basis has orthonormal rows. Squared coefficient error is proportional
        # to squared decoded RGB error before the shared display decoder's correction.
        error = (pred - truth[ids]).square().mean(1)
        loss = error.mean()
        lr = (
            0.0008
            * min(1, step / 75)
            * (0.07 + 0.465 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
        opt.step()
        if step % 64 == 0:
            swanlab.log({"train/cell_mse": loss.item(), "train/lr": lr}, step=step)
        if step % 1024 == 0:
            print(step, loss.item(), flush=True)
    torch.save(head.state_dict(), a.out / "weights.pt")
    head.eval()
    scores = {"train": evaluate(head, train, specs, dc, a.out)}
    dest = a.out / "dev"
    dest.mkdir()
    dev, ss = collect(a.root / "eval-cache", range(3, 7), dc, en)
    scores["dev"] = evaluate(head, dev, ss, dc, dest)
    shifted = [
        (
            torch.cat((item[0][:8], train[i // 17 * 17 + (i % 17 + 8) % 17][0][8:])),
            *item[1:],
        )
        for i, item in enumerate(train)
    ]
    dest = a.out / "wrong"
    dest.mkdir()
    scores["wrong_code"] = evaluate(head, shifted, specs, dc, dest)
    (a.out / "scores.json").write_text(json.dumps(scores))
    print(scores, flush=True)
    swanlab.log(
        {
            f"{s}/clip{k}_moving_db": v["moving_db"]
            for s, g in scores.items()
            for k, v in g.items()
        },
        step=a.steps,
    )
    swanlab.finish()


if __name__ == "__main__":
    main()
