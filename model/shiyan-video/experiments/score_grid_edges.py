"""Summarize excess gradient error on native-pixel grid boundaries in the moving ROI."""

import argparse
import json
from pathlib import Path

import numpy as np


def scores(original, output, origin, period):
    truth = original.astype("float32")
    residual = output.astype("float32") - truth
    active = np.abs(np.diff(truth.mean(-1), axis=0)) >= 5
    # Only differences within each four-frame block enter the motion mask.
    active[np.arange(1, len(truth)) % 4 == 0] = False
    sums = np.zeros(period, dtype=np.float64)
    counts = np.zeros(period, dtype=np.int64)
    for axis, offset in [(1, origin[1]), (2, origin[0])]:
        errors = np.abs(np.diff(residual[1:], axis=axis)).mean(-1)
        valid = np.take(active, range(1, active.shape[axis]), axis=axis)
        phases = (offset + np.arange(1, truth.shape[axis])) % period
        for phase in range(period):
            mask = np.compress(phases == phase, valid, axis=axis)
            values = np.compress(phases == phase, errors, axis=axis)
            sums[phase] += values[mask].sum(dtype=np.float64)
            counts[phase] += mask.sum()
    values = sums / np.maximum(counts, 1)
    return {
        "on_boundary": values[0],
        "off_boundary": sums[1:].sum() / max(1, counts[1:].sum()),
        "phase_mean": float(sums.sum() / max(1, counts.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--key", default="frames")
    parser.add_argument("--origin", nargs=2, type=int, required=True)
    args = parser.parse_args()
    with np.load(args.original) as source, np.load(args.candidate) as candidate:
        print(
            json.dumps(
                {
                    p: scores(source["original"], candidate[args.key], args.origin, p)
                    for p in (4, 8, 16)
                }
            )
        )


if __name__ == "__main__":
    main()
