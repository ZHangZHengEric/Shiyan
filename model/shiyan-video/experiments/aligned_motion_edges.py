"""Separate a small position error from missing edge contrast, using untouched training reconstructions."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def evaluate(original, frames):
    """Choose one offset per 16px patch by RGB agreement, then measure motion pixels and luma edges."""
    target = original.astype(np.float32)
    pred = frames.astype(np.float32)
    moved = np.abs(np.diff(target.mean(-1), axis=0)) >= 5
    n = raw = aligned = dot = power = p_count = displacement = 0
    for t in range(1, len(target)):
        if t % 4 == 0:
            continue
        for y in range(8, target.shape[1] - 23, 16):
            for x in range(8, target.shape[2] - 23, 16):
                mask = moved[t - 1, y : y + 16, x : x + 16]
                if mask.sum() < 8:
                    continue
                a = target[t, y : y + 16, x : x + 16]
                b = pred[t, y : y + 16, x : x + 16]
                win = pred[t, y - 8 : y + 24, x - 8 : x + 24]
                res = cv2.matchTemplate(win, a, cv2.TM_SQDIFF)
                dy, dx = np.unravel_index(res.argmin(), res.shape)
                registered = win[dy : dy + 16, dx : dx + 16]
                raw += np.square((a - b)[mask]).sum(dtype=np.float64)
                aligned += np.square((a - registered)[mask]).sum(dtype=np.float64)
                n += int(mask.sum())
                displacement += math.hypot(dx - 8, dy - 8)
                p_count += 1
                gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
                other = cv2.cvtColor(registered, cv2.COLOR_RGB2GRAY)
                for axis in (0, 1):
                    ga = np.diff(gray, axis=axis)
                    gb = np.diff(other, axis=axis)
                    active = (mask[1:] if axis == 0 else mask[:, 1:]) & (
                        np.abs(ga) >= 12
                    )
                    dot += (ga[active] * gb[active]).sum(dtype=np.float64)
                    power += np.square(ga[active]).sum(dtype=np.float64)
    return dict(
        pixels=n,
        patches=p_count,
        raw_sse=raw,
        aligned_sse=aligned,
        edge_dot=dot,
        edge_energy=power,
        offset_sum=displacement,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source",
        type=Path,
        help="Directory of clip-{i}.npz files with original RGB crops.",
    )
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--key", default="frames")
    a = p.parse_args()
    cv2.setNumThreads(1)
    rows = {}
    for i in range(3):
        f = f"clip-{i}.npz"
        rows[i] = evaluate(
            np.load(a.source / f)["original"], np.load(a.candidate / f)[a.key]
        )
    total = {k: sum(row[k] for row in rows.values()) for k in rows[0]}

    def db(s):
        return -10 * math.log10(s / (3 * 255**2 * total["pixels"]))

    stats = dict(
        before_db=db(total["raw_sse"]),
        after_db=db(total["aligned_sse"]),
        edge_contrast=total["edge_dot"] / total["edge_energy"],
        mean_patch_shift=total["offset_sum"] / total["patches"],
    )
    a.out.write_text(json.dumps(dict(rows=rows, total=total, summary=stats)))
    print(stats, flush=True)


if __name__ == "__main__":
    main()
