"""Measure edge recovery and width in original, moving training hand crops after a local shift."""

import argparse
import json
from pathlib import Path

import numpy as np


def luminance(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def ramp_width(profiles):
    left = profiles[:, :3].mean(1)
    span = profiles[:, -3:].mean(1) - left
    norm = (profiles - left[:, None]) / np.maximum(span[:, None], 1e-5)

    # Use the first upward crossing with linear interpolation between pixel centers.
    def cross(level):
        idx = (norm >= level).argmax(1).clip(1, norm.shape[1] - 1)
        a = norm[np.arange(len(idx)), idx - 1]
        b = norm[np.arange(len(idx)), idx]
        return idx - 1 + ((level - a) / np.maximum(b - a, 1e-5)).clip(0, 1)

    return cross(0.9) - cross(0.1), span


def select_edges(original):
    gray = luminance(original)
    active = np.abs(np.diff(original.astype(np.float32).mean(-1), axis=0)) >= 5
    selected = []
    for t in range(1, len(gray)):
        if t % 4 == 0:
            continue
        for transpose in (False, True):
            g = gray[t].T if transpose else gray[t]
            mask = active[t - 1].T if transpose else active[t - 1]
            y, x = np.where(
                mask[:, 14:-14] & (np.abs(g[:, 15:-13] - g[:, 14:-14]) >= 12)
            )
            x += 14
            profiles = g[y[:, None], x[:, None] + np.arange(-6, 8)]
            direction = np.sign(profiles[:, -3:].mean(1) - profiles[:, :3].mean(1))
            p = profiles * direction[:, None]
            width, contrast = ramp_width(p)
            gradient = np.diff(p, axis=1)
            interior_peak = gradient[:, 6]
            keep = (
                (contrast >= 40)
                & (width <= 4)
                & (width >= 0.5)
                & (np.ptp(p[:, :3], axis=1) <= 10)
                & (np.ptp(p[:, -3:], axis=1) <= 10)
                & (np.abs(gradient).sum(1) <= 1.4 * contrast)
                & (interior_peak >= gradient.max(1))
                & (interior_peak >= 12)
            )
            if keep.any():
                selected.append(
                    (
                        t,
                        transpose,
                        y[keep],
                        x[keep],
                        direction[keep],
                        p[keep],
                        width[keep],
                        contrast[keep],
                    )
                )
    return selected


def measure(gray, selected):
    widths, original_widths, gains, present = [], [], [], []
    for t, transpose, y, x, sign, truth, width, contrast in selected:
        g = gray[t].T if transpose else gray[t]
        window = g[y[:, None], x[:, None] + np.arange(-12, 14)] * sign[:, None]
        shifted = np.lib.stride_tricks.sliding_window_view(window, 14, axis=1)
        shift = ((shifted - truth[:, None]) ** 2).mean(-1).argmin(1)
        selected_profile = shifted[np.arange(len(x)), shift]
        pred_width, pred_contrast = ramp_width(selected_profile)
        gain = pred_contrast / contrast
        visible = (gain >= 0.50) & (pred_width > 0)
        widths.extend(pred_width[visible])
        original_widths.extend(width[visible])
        gains.extend(gain)
        present.extend(visible)
    return widths, original_widths, gains, present


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "candidates",
        nargs="+",
        help="name=directory; signed local offsets cover +/-6 pixels.",
    )
    args = p.parse_args()
    methods = [("original", args.source, "original"), ("codec", args.source, "codec")]
    for arg in args.candidates:
        name, directory = arg.split("=", 1)
        methods.append((name, Path(directory), "frames"))
    accum = {name: [[], [], [], []] for name, _, _ in methods}
    counts = []
    for i in range(3):
        filename = f"clip-{i}.npz"
        with np.load(args.source / filename) as data:
            selected = select_edges(data["original"])
        counts.append(sum(len(row[2]) for row in selected))
        for name, directory, key in methods:
            with np.load(directory / filename) as data:
                part = measure(luminance(data[key]), selected)
            for dst, src in zip(accum[name], part):
                dst.extend(src)
    summary = {}
    for name, (widths, reference, gains, present) in accum.items():
        summary[name] = dict(
            edges=len(present),
            recovered_fraction=float(np.mean(present)),
            median_gain=float(np.median(gains)),
            median_width_px=float(np.median(widths)),
            matched_original_width_px=float(np.median(reference)),
        )
    args.out.write_text(json.dumps(dict(clip_edges=counts, methods=summary), indent=2))


if __name__ == "__main__":
    main()
