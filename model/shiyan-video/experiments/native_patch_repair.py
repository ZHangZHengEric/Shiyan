"""Train a native-pixel residual readout on receiver-visible patch predictions and true history."""

import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pretrain_visual import read_frames
from patch_motion import COUNTS, PatchMotion, unpack_leaf
from lapped_patch import decode_block
from sharp_packet import unpack_bits
from score_sharp_packet import DisplayCodec, rgba


def edge_map(wire, h, w):
    maps = np.zeros((4, h, w), "uint8")
    for f, v in enumerate(unpack_bits(wire).reshape(4, 512)):
        pos = 1
        for _ in range(int(v[0])):
            side, _, mode, x, y, _, _ = unpack_leaf(v[pos:])
            maps[f, y : y + side, x] = 255
            maps[f, y : y + side, x + side - 1] = 255
            maps[f, y, x : x + side] = 255
            maps[f, y + side - 1, x : x + side] = 255
            pos += 5 + (3 if mode else 0) + 2 * COUNTS[mode]
    return maps


def tensor(frames):
    return (
        torch.as_tensor(np.ascontiguousarray(frames), device="cuda")
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )


def prepare(a, dc):
    rows = json.loads(a.manifest.read_text())["train"]
    excluded = {
        torch.load(
            a.root.parent / f"cache/clip-{i}.pt", weights_only=True, map_location="cpu"
        )["spec"]["file"]
        for i in range(3)
    }
    eligible = [row for row in rows if Path(row["file"]).name not in excluded]
    for i, row in enumerate(eligible):
        if i % a.shards != a.shard:
            continue
        rng = np.random.default_rng(3029 + i)
        starts = np.linspace(1, row["used_frames"] // 4 - 2, 8, dtype=int)
        for j, start in enumerate(starts):
            raw = read_frames(
                a.manifest.parent / row["file"],
                4 * (int(start) - 1),
                8,
                native=True,
                max_edge=1024,
            )
            history = rgba(
                dc.decode(dc.codec.encode_blocks(tensor(raw[:4])[None])[0][0], False)
            )
            gt = raw[4:]
            alg = PatchMotion()
            wire = alg.encode(gt, history)
            decoded = alg.decode(wire, history)
            h, w = gt.shape[1:3]
            edges = edge_map(wire, h, w)
            mass = np.abs(gt.astype("f") - history[-1]).mean((0, 3))
            mass = cv2.resize(mass, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
            mass = np.maximum(mass - 3, 0) ** 1.5 + 0.02
            centers = rng.choice(
                mass.size,
                size=3,
                p=(mass / mass.sum(dtype=np.float64)).ravel().astype("d")
                / (mass / mass.sum(dtype=np.float64)).sum(dtype="d"),
            )
            centers = np.r_[centers, rng.integers(mass.size)]
            imgs = []
            maps = []
            for center in centers:
                cy, cx = divmod(int(center), mass.shape[1])
                y = int(np.clip(cy * 8 - 56, 0, h - 112))
                x = int(np.clip(cx * 8 - 56, 0, w - 112))
                sl = (slice(y, y + 112), slice(x, x + 112))
                imgs.append(np.concatenate((history, decoded, gt))[:, sl[0], sl[1]])
                maps.append(edges[:, sl[0], sl[1]])
            np.savez_compressed(
                a.data / f"{i:02d}-{j}.npz", rgb=np.stack(imgs), edge=np.stack(maps)
            )
        print(row["file"], flush=True)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.3 * self.layers(x)


class Repair(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.high = nn.Sequential(nn.Conv2d(28, w, 3, padding=1), Block(w))
        self.low = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1),
            Block(w * 2),
            Block(w * 2),
            Block(w * 2),
        )
        self.final = nn.Sequential(
            nn.Conv2d(w * 3, w, 3, padding=1),
            nn.SiLU(),
            Block(w),
            nn.Conv2d(w, 12, 3, padding=1),
        )
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)

    def forward(self, hist, decoded, edge):
        hi = self.high(torch.cat((hist - 0.5, decoded - 0.5, edge), 1))
        lo = F.interpolate(
            self.low(hi), size=hi.shape[-2:], mode="bilinear", align_corners=False
        )
        return decoded + self.final(torch.cat((lo, hi), 1)).float()


def train(a):
    import swanlab

    rng = np.random.default_rng(157)
    torch.manual_seed(157)
    files = sorted(a.data.glob("*.npz"))
    if len(files) != 47 * 8:
        raise ValueError(f"expected 376 distinct blocks, got {len(files)}")
    data = []
    edge = []
    for file in files:
        with np.load(file) as f:
            data.append(f["rgb"])
            edge.append(f["edge"])
    data = np.concatenate(data)
    edge = np.concatenate(edge)
    net = Repair().cuda().to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=True)
    swanlab.init(
        project="shiyan-video",
        name="native-history-patch-repair",
        mode="online",
        public=False,
        on_online_error="raise",
        config={
            "blocks": len(files),
            "steps": a.steps,
            "params": sum(p.numel() for p in net.parameters()),
        },
    )
    for step in range(1, a.steps + 1):
        ids = rng.integers(len(data), size=12)
        rgb = (
            torch.as_tensor(data[ids], device="cuda").permute(0, 1, 4, 2, 3).float()
            / 255
        )
        em = torch.as_tensor(edge[ids], device="cuda").float() / 255
        hist, pred, gt = rgb.split(4, 1)
        with torch.autocast("cuda", torch.bfloat16):
            p = net(hist.flatten(1, 2), pred.flatten(1, 2), em).reshape_as(gt)
        error = (p - gt).square().mean(2)
        m = gt.mean(2).diff(dim=1).abs() >= 5 / 255
        loss = error.mean() + 0.65 * (error[:, 1:] * m).sum() / m.sum().clamp_min(1)
        lr = (
            0.0005
            * min(1, step / 32)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        )
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optim.step()
        if step % 32 == 0:
            swanlab.log({"train/loss": loss.item(), "train/lr": lr}, step=step)
    torch.save(net.state_dict(), a.out / "weights.pt")
    net.eval()
    with torch.inference_mode():
        evaluate(a, net)
    swanlab.finish()


def evaluate(a, net):
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    result = {}
    for split, cache, indices in [
        ("train", a.root.parent / "cache", range(3)),
        ("dev", a.root / "eval-cache", range(3, 7)),
    ]:
        for i in indices:
            tag = f"{split}-{i}"
            c = torch.load(
                cache / f"clip-{i}.pt", weights_only=True, map_location="cpu"
            )
            truth = c["target"].unflatten(0, (-1, 4)).cuda().float() / 255
            h, w = truth.shape[-2:]
            x, y, r, b = c["spec"]["relative_box"]
            sy = slice(round(y * h), round(b * h))
            sx = slice(round(x * w), round(r * w))
            source = (a.experiment / f"patch-{tag}/packets.bin").read_bytes()
            sums = {}
            n = 0
            panels = {}
            for j in range(1, len(truth)):
                hist = rgba(dc.decode(c["truth"][j - 1 : j].cuda(), False))
                gt = truth[j]
                m = (gt.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
                n += int(m.sum())
                refined = (a.experiment / f"refine-{tag}/block-{j}.bin").read_bytes()
                for mode, wire in [
                    ("direct", source[(j - 1) * 4096 : j * 4096]),
                    ("fitted", refined),
                ]:
                    pix = (
                        PatchMotion().decode(wire, hist)
                        if mode == "direct"
                        else decode_block(wire, hist)["unchanged"]
                    )
                    edge = (
                        torch.as_tensor(edge_map(wire, h, w), device="cuda")[
                            None
                        ].float()
                        / 255
                    )
                    base = tensor(pix)
                    with torch.autocast("cuda", torch.bfloat16):
                        pred = net(
                            tensor(hist).reshape(1, 12, h, w),
                            base.reshape(1, 12, h, w),
                            edge,
                        ).reshape_as(base)
                    for key, raw in [(mode, base), (mode + "-repair", pred)]:
                        im = dc.decode(dc.codec.encode_blocks(raw[None])[0][0])
                        e = (im - gt).square().mean(1)
                        sums.setdefault(key, np.zeros(2))[:] += [
                            e[1:, sy, sx][m].double().sum().item(),
                            e.double().mean().item(),
                        ]
                        panels.setdefault(key, []).append(rgba(im)[:, sy, sx])
            result[tag] = {
                k: dict(
                    moving_db=-10 * np.log10(v[0] / n),
                    pixels=n,
                    full_db=-10 * np.log10(v[1] / (len(truth) - 1)),
                )
                for k, v in sums.items()
            }
            np.savez_compressed(
                a.out / f"{tag}.npz",
                **{k: np.concatenate(v) for k, v in panels.items()},
            )
            print(tag, result[tag], flush=True)
            (a.out / "scores.json").write_text(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("manifest", "root", "experiment", "data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--steps", type=int, default=1536)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.prepare:
        a.data.mkdir(exist_ok=True)
        with torch.inference_mode():
            prepare(a, DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda"))
    else:
        a.out.mkdir()
        train(a)
