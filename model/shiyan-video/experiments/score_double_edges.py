"""Count split transitions where the original moving hand has a single sharp edge."""

import argparse
import csv
from pathlib import Path

import numpy as np

from profile_train_edges import luminance, select_edges


def split_transition(profiles, contrast):
    slopes = np.diff(profiles, axis=1)
    peaks = np.zeros_like(slopes, dtype=bool)
    peaks[:, 1:-1] = (
        (slopes[:, 1:-1] > slopes[:, :-2])
        & (slopes[:, 1:-1] >= slopes[:, 2:])
        & (slopes[:, 1:-1] >= 0.15 * contrast[:, None])
    )
    double = np.zeros(len(profiles), dtype=bool)
    for left in range(1, slopes.shape[1] - 4):
        for right in range(left + 3, min(left + 9, slopes.shape[1] - 1)):
            lower = np.minimum(slopes[:, left], slopes[:, right])
            dip = slopes[:, left + 1 : right].min(1)
            double |= peaks[:, left] & peaks[:, right] & (dip <= 0.5 * lower)
    return double


def count_transitions(selected, predicted):
    gray = luminance(predicted)
    total = doubled = vanished = 0
    for t, transpose, y, x, sign, truth, _, contrast in selected:
        g = gray[t].T if transpose else gray[t]
        window = g[y[:, None], x[:, None] + np.arange(-12, 14)] * sign[:, None]
        candidates = np.lib.stride_tricks.sliding_window_view(window, 14, axis=1)
        shift = np.square(candidates - truth[:, None]).mean(-1).argmin(1)
        profile = candidates[np.arange(len(x)), shift]
        eligible = ~split_transition(truth, contrast)
        gain = (profile[:, -3:].mean(1) - profile[:, :3].mean(1)) / contrast
        total += eligible.sum()
        doubled += (eligible & split_transition(profile, contrast)).sum()
        vanished += (eligible & (gain < 0.5)).sum()
    return np.array([total, doubled, vanished])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("methods", nargs="+", help="name=directory:key")
    args = parser.parse_args()
    with args.output.open("w", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(
            ("clip", "method", "single_source_edges", "double_peaks", "low_contrast")
        )
        for i in range(3):
            filename = f"clip-{i}.npz"
            with np.load(args.source / filename) as source:
                truth = source["original"]
            selected = select_edges(truth)
            for entry in args.methods:
                name, value = entry.split("=", 1)
                folder, key = value.rsplit(":", 1)
                with np.load(Path(folder) / filename) as z:
                    if not np.array_equal(truth, z["original"]):
                        raise ValueError(f"mismatched source in {entry} clip {i}")
                    counts = count_transitions(selected, z[key])
                table.writerow([i, name, *counts])


if __name__ == "__main__":
    main()
