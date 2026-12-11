"""Replay each saved 4096-byte block and separate placement, correction, and coverage error."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from patch_motion import COUNTS, PatchMotion, unpack_leaf
from sharp_packet import unpack_bits
from score_sharp_packet import DisplayCodec, rgba


def intervened(packet, hist, gt, mode):
    recent = []
    alg = PatchMotion()
    for index, values in enumerate(unpack_bits(packet).reshape(4, 512)):
        refs = alg.refs(hist, recent)
        out = refs[0].copy()
        pos = 1
        for _ in range(int(values[0])):
            side, ri, mid, x, y, dx, dy = unpack_leaf(values[pos:])
            if mode == "exact_support":
                out[y : y + side, x : x + side] = gt[index, y : y + side, x : x + side]
            else:
                ref = refs[ri]
                h, w = ref.shape[:2]
                xx = int(np.clip(x + dx, 0, w - side))
                yy = int(np.clip(y + dy, 0, h - side))
                out[y : y + side, x : x + side] = ref[yy : yy + side, xx : xx + side]
            pos += 5 + (3 if mid else 0) + 2 * COUNTS[mid]
        recent.append(out)
    return np.stack(recent)


def evaluate(cache, index, packets, outdir):
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    c = torch.load(cache / f"clip-{index}.pt", map_location="cpu", weights_only=True)
    gt = c["target"].unflatten(0, (-1, 4)).cuda().float() / 255
    source = (
        c["target"]
        .permute(0, 2, 3, 1)
        .numpy()
        .reshape(len(gt), 4, *c["target"].shape[-2:], 3)
    )
    h, w = gt.shape[-2:]
    x, y, r, b = c["spec"]["relative_box"]
    sy = slice(round(y * h), round(b * h))
    sx = slice(round(x * w), round(r * w))
    wire = packets.read_bytes()
    assert len(wire) == (len(gt) - 1) * 4096
    totals = {}
    frames = {}
    pixels = 0
    hist = []
    for j in range(len(gt)):
        if j:
            block = wire[(j - 1) * 4096 : j * 4096]
            motion = (gt[j].mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            pixels += int(motion.sum())
            candidates = {
                "direct": PatchMotion().decode(block, hist),
                "motion_only": intervened(block, hist, source[j], "motion_only"),
                "exact_support": intervened(block, hist, source[j], "exact_support"),
            }
            for label, arr in candidates.items():
                pred = dc.project(arr)
                error = (pred - gt[j]).square().mean(1)
                total = totals.setdefault(label, np.zeros(2))
                total += (
                    error[1:, sy, sx][motion].sum(dtype=torch.float64).item(),
                    error.mean(dtype=torch.float64).item(),
                )
                frames.setdefault(label, []).append(rgba(pred)[:, sy, sx])
        hist.extend(rgba(dc.decode(c["truth"][j : j + 1].cuda(), False)))
    scores = {
        k: dict(
            moving_db=-10 * np.log10(v[0] / pixels),
            full_db=-10 * np.log10(v[1] / (len(gt) - 1)),
            pixels=pixels,
        )
        for k, v in totals.items()
    }
    (outdir / "paired.json").write_text(json.dumps(scores))
    np.savez_compressed(
        outdir / "paired.npz", **{k: np.concatenate(v) for k, v in frames.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("dir", type=Path)
    p.add_argument("index", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        evaluate(a.cache, a.index, a.dir / "packets.bin", a.dir)
