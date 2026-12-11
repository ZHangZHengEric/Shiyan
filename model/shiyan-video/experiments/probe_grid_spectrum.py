"""Measure narrow periodic errors in moving regions of paired lossless RGB reconstructions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


SIZE = 64
PERIODS = (16, 8, 4)
WEIGHTS = ("l1", "w0.025", "w0.05", "w0.1", "w0.2")


def narrow_band(power, period):
    """Compare energy on both axes with neighboring bins on the same axes."""
    k = SIZE // period

    def axial(j):
        return (power[..., j, 0] + power[..., 0, j]) * 0.5

    return axial(k), 0.5 * (axial(k - 1) + axial(k + 1))


def windows(target):
    # Include only within-block transitions. Choose windows using the original alone.
    motion = np.abs(np.diff(target.astype("f").mean(-1), axis=0)) >= 5
    for y in range(0, target.shape[1] - SIZE + 1, SIZE // 2):
        for x in range(0, target.shape[2] - SIZE + 1, SIZE // 2):
            rows, cols = slice(y, y + SIZE), slice(x, x + SIZE)
            valid = (motion[:, rows, cols].mean((1, 2)) >= 0.15) & (
                np.arange(1, len(target)) % 4 != 0
            )
            if valid.any():
                yield np.flatnonzero(valid) + 1, rows, cols


def run(codec_dir, panel_dir, out):
    weights = np.outer(np.hanning(SIZE), np.hanning(SIZE))
    with out.open("w", newline="") as f:
        table = csv.writer(f, delimiter="\t", lineterminator="\n")
        table.writerow(
            [
                "clip",
                "path",
                "period_px",
                "windows",
                "line_power",
                "neighbor_power",
                "ratio",
            ]
        )
        for i in range(3):
            meta = json.loads((panel_dir / f"panel-{i}.json").read_text())
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    str(panel_dir / f"panel-{i}.avi"),
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
                raise ValueError("lossless panel checksum mismatch")
            target, *pred = np.split(
                np.frombuffer(raw, dtype="u1").reshape(meta["shape"]), 6, axis=2
            )
            with np.load(codec_dir / f"clip-{i}.npz") as c:
                if not np.array_equal(c["original"], target):
                    raise ValueError(
                        "codec pixels and panel refer to different targets"
                    )
                decoded = c["codec"]
            sites = list(windows(target))
            for name, im in zip(("codec", *WEIGHTS), (decoded, *pred)):
                # Subtract the true matching frame before measuring the spectrum;
                # ordinary scene texture that was correctly reconstructed cancels.
                error = (im.astype("f") - target.astype("f")) @ np.array(
                    [0.299, 0.587, 0.114], dtype="f"
                )
                sums = np.zeros((len(PERIODS), 2))
                count = 0
                for idx, y, x in sites:
                    patch = error[idx, y, x]
                    mean = (patch * weights).sum((1, 2), keepdims=True) / weights.sum()
                    spectrum = np.fft.rfft2((patch - mean) * weights)
                    power = spectrum.real**2 + spectrum.imag**2
                    for j, period in enumerate(PERIODS):
                        sums[j] += np.array(narrow_band(power, period)).sum(1)
                    count += len(idx)
                if count == 0:
                    raise ValueError("no moving windows")
                for period, (signal, neighbors) in zip(PERIODS, sums):
                    table.writerow(
                        [i, name, period, count, signal, neighbors, signal / neighbors]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("codec_dir", "panel_dir", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.codec_dir, a.panel_dir, a.out)
