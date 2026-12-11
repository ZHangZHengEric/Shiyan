"""Measure how much of a seen hand crop can be copied from the actual preceding block."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from score_sharp_packet import DisplayCodec, rgba


def copy_best_tiles(target, previous, origin, tile, radius):
    """Use the supplied query to select one intact history tile, without blending."""
    x0, y0 = origin
    height, width = target.shape[:2]
    image_height, image_width = previous.shape[1:3]
    last = np.empty_like(target)
    best = np.empty_like(target)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            patch = target[y : y + tile, x : x + tile]
            h, w = patch.shape[:2]
            left = max(0, x0 + x - radius)
            top = max(0, y0 + y - radius)
            right = min(image_width, x0 + x + w + radius)
            bottom = min(image_height, y0 + y + h + radius)
            best_score = float("inf")
            for i, frame in enumerate(previous):
                search = frame[top:bottom, left:right]
                scores = cv2.matchTemplate(search, patch, cv2.TM_SQDIFF)
                value, _, (dx, dy), _ = cv2.minMaxLoc(scores)
                candidate = search[dy : dy + h, dx : dx + w]
                if i == len(previous) - 1:
                    last[y : y + h, x : x + w] = candidate
                if value < best_score:
                    best_score = value
                    best[y : y + h, x : x + w] = candidate
    return last, best


def oracle_gate(actual, baseline, copied, tile):
    """Choose the lower RGB error at each tile to diagnose complementarity."""
    out = baseline.copy()
    for y in range(0, len(actual), tile):
        for x in range(0, actual.shape[1], tile):
            tile_slice = (slice(y, y + tile), slice(x, x + tile))
            target = actual[tile_slice].astype(np.float32)
            copy_error = np.square(copied[tile_slice] - target).sum()
            base_error = np.square(baseline[tile_slice] - target).sum()
            if copy_error < base_error:
                out[tile_slice] = copied[tile_slice]
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("source", type=Path, help="paired original 144-pixel crops")
    p.add_argument("output", type=Path)
    p.add_argument("--tile", type=int, default=12)
    p.add_argument("--radius", type=int, default=24)
    args = p.parse_args()
    if args.tile < 1 or args.radius < 0:
        p.error("expected a positive tile width and a nonnegative search radius")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    codec = DisplayCodec(args.cache / "decoder.pt", "cuda")
    args.output.mkdir(exist_ok=False)
    (args.output / "settings.json").write_text(
        json.dumps(dict(tile=args.tile, radius=args.radius, history_frames=4))
    )
    for i in range(3):
        clip = torch.load(args.cache / f"clip-{i}.pt", weights_only=True, mmap=True)
        blocks = clip["target"].reshape(-1, 4, 3, 576, 1024)
        grids = clip["truth"]
        x, y, r, b = (
            round(v * unit)
            for v, unit in zip(clip["spec"]["relative_box"], (1024, 576, 1024, 576))
        )
        with np.load(args.source / f"clip-{i}.npz") as panel:
            original = panel["original"]
            baseline = panel["initial"]
        if len(original) != 4 * (len(blocks) - 1):
            raise ValueError("evaluation block count differs from the source")
        results = {
            k: [] for k in ("unchanged", "last", "four", "from_hint", "oracle_gate")
        }
        for j in range(1, len(blocks)):
            previous = rgba(codec.decode(grids[j - 1 : j].cuda().bfloat16().float()))
            actual = blocks[j, :, :, y:b, x:r].permute(0, 2, 3, 1).numpy()
            if not np.array_equal(actual, original[(j - 1) * 4 : j * 4]):
                raise ValueError("evaluation frames differ from the source")
            for index, frame in enumerate(actual):
                hint = baseline[(j - 1) * 4 + index]
                _, from_hint = copy_best_tiles(
                    hint, previous, (x, y), args.tile, args.radius
                )
                last, four = copy_best_tiles(
                    frame, previous, (x, y), args.tile, args.radius
                )
                results["unchanged"].append(previous[-1, y:b, x:r])
                results["last"].append(last)
                results["four"].append(four)
                results["from_hint"].append(from_hint)
                results["oracle_gate"].append(oracle_gate(frame, hint, four, args.tile))
        np.savez_compressed(
            args.output / f"clip-{i}.npz",
            **{k: np.stack(v) for k, v in results.items()},
        )


if __name__ == "__main__":
    main()
