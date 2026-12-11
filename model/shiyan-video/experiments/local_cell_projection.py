"""Fit a position-specific projection from a shared block code to native codec cells."""

import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from torch import nn
from coordinate_latent_head import collect, evaluate
from region_codec import RegionCodec
from score_sharp_packet import DisplayCodec


class LocalProjection(nn.Module):
    def __init__(self, shape, tile, rank, code_mean, code_scale, channel_scale):
        super().__init__()
        gh, gw = shape
        cells = gh * gw
        pos = torch.arange(cells)
        tile_ids = (pos // gw // tile) * math.ceil(gw / tile) + (pos % gw // tile)
        self.register_buffer("tile_ids", tile_ids, persistent=False)
        self.register_buffer("code_mean", code_mean)
        self.register_buffer("code_scale", code_scale)
        self.register_buffer("channel_scale", channel_scale)
        self.code = nn.Sequential(nn.Linear(2048, 512), nn.SiLU(), nn.Linear(512, 384))
        self.history = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 384))
        self.position = nn.Embedding(cells, 384)
        self.mix = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 768), nn.SiLU(), nn.Linear(768, 384)
        )
        self.expand = nn.Linear(384, 4 * rank)
        self.weights = nn.Parameter(
            torch.randn(int(tile_ids[-1]) + 1, rank, 256) * (0.1 / math.sqrt(rank))
        )

    def condition(self, code):
        return self.code((code - self.code_mean) / self.code_scale)

    def grid(self, history, pos, condition):
        # Each sampled spatial cell processes all sampled blocks with one matrix multiply.
        x = self.history(history) + self.position(pos)[:, None] + condition[None]
        feat = self.expand(x + self.mix(x))
        rank = self.weights.shape[1]
        delta = torch.bmm(
            feat.reshape(len(pos), -1, rank), self.weights[self.tile_ids[pos]]
        )
        delta = delta.float().reshape(*x.shape[:2], 4, 256) * self.channel_scale
        return (history[..., None, -256:] + delta).flatten(-2)

    def forward(self, history, pos, condition):
        return self.grid(history[:, None], pos, condition)[:, 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--rank", type=int, default=96)
    parser.add_argument(
        "--tile",
        type=int,
        default=1,
        help="Side length in codec cells sharing one output projection.",
    )
    parser.add_argument(
        "--init",
        type=Path,
        help="Start a fresh optimizer from a trained head of the same shape.",
    )
    parser.add_argument("--lr", type=float, default=0.0015)
    args = parser.parse_args()
    if args.tile < 1:
        parser.error("--tile must be positive")
    args.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(1311)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name="train51-local-cell-projection",
        mode="online",
        on_online_error="raise",
        config={
            "steps": args.steps,
            "rank": args.rank,
            "tile": args.tile,
            "training_blocks": 51,
            "peak_lr": args.lr,
            "init": str(args.init) if args.init else "random",
        },
    )
    dc = DisplayCodec(args.root.parent / "cache/decoder.pt", "cuda")
    en = RegionCodec().cuda().eval()
    en.load_state_dict(
        torch.load(args.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    samples, specs = collect(args.root.parent / "cache", range(3), dc, en)
    codes = torch.stack([item[0] for item in samples])
    hist = (
        torch.stack([item[1] for item in samples])
        .flatten(1, 2)
        .transpose(0, 1)
        .contiguous()
    )
    target = (
        torch.stack([item[2] for item in samples])
        .flatten(1, 2)
        .transpose(0, 1)
        .contiguous()
    )
    residual = target.unflatten(-1, (4, 256)) - hist[..., None, -256:]
    scale = residual.square().mean((0, 1, 2)).clamp_min(1e-6).sqrt()
    del residual
    head = LocalProjection(
        samples[0][1].shape[:2],
        args.tile,
        args.rank,
        codes.mean(0),
        codes.std(0).clamp_min(0.01),
        scale,
    ).cuda()
    if args.init:
        head.load_state_dict(torch.load(args.init, weights_only=True))
    mass = torch.stack([item[4] for item in samples]).mean(0).flatten().clamp_min(0)
    mass = 0.75 * mass / mass.sum() + 0.25 / len(hist)
    optimizer = torch.optim.AdamW(head.parameters(), fused=True, weight_decay=0.001)
    scores = {}
    for step in range(1, args.steps + 1):
        pos = torch.multinomial(mass, 64, replacement=False)
        with torch.autocast("cuda", torch.bfloat16):
            pred = head.grid(hist[pos], pos, head.condition(codes))
        error = (pred - target[pos]).unflatten(-1, (4, 256)) / scale.sqrt()
        loss = error.square().mean()
        lr = (
            args.lr
            * min(step / 64, 1)
            * (0.12 + 0.44 * (1 + math.cos(math.pi * step / args.steps)))
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        optimizer.step()
        if step % 64 == 0:
            swanlab.log({"train/loss": loss.item(), "train/lr": lr}, step=step)
        if step % 2048 == 0 or step == args.steps:
            dest = args.out / f"step-{step}"
            dest.mkdir()
            scores["train"] = evaluate(head, samples, specs, dc, dest)
            mse = sum(
                row["pixels"] * 10 ** (-row["moving_db"] / 10)
                for row in scores["train"].values()
            ) / sum(row["pixels"] for row in scores["train"].values())
            db = -10 * math.log10(mse)
            (dest / "scores.json").write_text(json.dumps(scores))
            swanlab.log({"train/hand_motion_psnr": db}, step=step)
            print(step, db, flush=True)
    torch.save(head.state_dict(), args.out / "weights.pt")
    swapped = [
        (
            torch.cat((item[0][:8], samples[i // 17 * 17 + (i % 17 + 8) % 17][0][8:])),
            *item[1:],
        )
        for i, item in enumerate(samples)
    ]
    other = args.out / "wrong"
    other.mkdir()
    scores["wrong_code"] = evaluate(head, swapped, specs, dc, other)
    scores["parameters"] = sum(p.numel() for p in head.parameters())
    (args.out / "scores.json").write_text(json.dumps(scores))
    swanlab.finish()


if __name__ == "__main__":
    main()
