"""Count false sharp jumps on flat source surfaces near real hand movement."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def count_seams(truth, predicted, origin, period):
    # Counts are weighted by observed adjacent pixel pairs, separately on and off grid.
    real = truth.astype(np.int16)
    pred = predicted.astype(np.int16)
    moving = np.abs(np.diff(real.mean(-1), axis=0)) >= 5
    near = np.stack(
        [
            cv2.dilate(m.astype("uint8"), np.ones((9, 9), "uint8")).astype(bool)
            for m in moving
        ]
    )
    within = np.arange(1, len(real)) % 4 != 0
    counts = np.zeros((len(real) - 1, 2, 2), dtype=np.int64)
    for axis, offset in [(1, origin[1]), (2, origin[0])]:
        size = real.shape[axis]
        flat = np.abs(np.diff(real[1:], axis=axis)).max(-1) <= 2
        jumps = np.abs(np.diff(pred[1:], axis=axis)).mean(-1) >= 8
        eligible = (
            flat & np.take(near, np.arange(1, size), axis=axis) & within[:, None, None]
        )
        seam = (np.arange(1, size) + offset) % period == 0
        for i, mask in enumerate((seam, ~seam)):
            counts[:, i, 0] += np.compress(mask, eligible, axis=axis).sum((1, 2))
            counts[:, i, 1] += np.compress(mask, eligible & jumps, axis=axis).sum(
                (1, 2)
            )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("methods", nargs="+", help="name=directory:key")
    a = parser.parse_args()
    with a.out.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "clip",
                "frame",
                "method",
                "period_px",
                "grid_pairs",
                "grid_jumps",
                "interior_pairs",
                "interior_jumps",
            )
        )
        for i, spec in enumerate(json.loads(a.panels.read_text())):
            origin = tuple(
                round(x * n) for x, n in zip(spec["relative_box"], (1024, 576))
            )
            same = None
            for method in a.methods:
                name, value = method.split("=", 1)
                folder, key = value.rsplit(":", 1)
                with np.load(Path(folder) / f"clip-{i}.npz") as data:
                    truth, pred = data["original"], data[key]
                if same is not None and not np.array_equal(truth, same):
                    raise ValueError(f"different source for {method}")
                same = truth
                for period in (8, 16, 32):
                    counts = count_seams(truth, pred, origin, period)
                    writer.writerow((i, "ALL", name, period, *counts.sum(0).flatten()))
                    if i == 0:
                        for frame in (251, 279):
                            j = frame - spec["first_frame"] - 5
                            writer.writerow(
                                (i, frame, name, period, *counts[j].flatten())
                            )


if __name__ == "__main__":
    main()
