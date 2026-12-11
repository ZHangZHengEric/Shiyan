"""Separate hand pixels directly supervised by each block's native training crop."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "specs", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("methods", nargs="+", help="name=clip directory")
    args = parser.parse_args()
    rows = json.loads((args.cache / "grids/sources.json").read_text())
    specs = json.loads(args.specs.read_text())
    record_by_file = {Path(row["file"]).name: i for i, row in enumerate(rows)}
    if len(record_by_file) != len(rows):
        raise ValueError("duplicate recording basename")
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "clip",
                "block",
                "method",
                "directly_supervised",
                "moving_pixels",
                "rgb_mse_sum_u8",
            )
        )
        for i, spec in enumerate(specs):
            rec = record_by_file[spec["file"]]
            coords = np.load(
                args.cache / "native-crops" / f"{rec}-xy.npy", mmap_mode="r"
            )
            training = np.load(
                args.cache / "native-crops" / f"{rec}-truth.npy", mmap_mode="r"
            )
            x0, y0 = (round(p * n) for p, n in zip(spec["relative_box"], (1024, 576)))
            first = spec["first_frame"] // 4
            reference = None
            for entry in args.methods:
                name, folder = entry.split("=", 1)
                with np.load(Path(folder) / f"clip-{i}.npz") as z:
                    gt = z["original"]
                    pred = z["frames"]
                if reference is not None and not np.array_equal(reference, gt):
                    raise ValueError(f"source mismatch in {entry}")
                reference = gt
                gt = gt.astype("f").reshape(-1, 4, *gt.shape[1:])
                pred = pred.astype("f").reshape(gt.shape)
                yy, xx = np.mgrid[: gt.shape[2], : gt.shape[3]]
                moved = np.abs(np.diff(gt.mean(-1), axis=1)) >= 5
                errors = np.square(pred[:, 1:] - gt[:, 1:]).mean(-1)
                for j in range(len(gt)):
                    # The first scored block follows the warm block. Array index zero
                    # describes recording block one because training omits block zero.
                    x, y = coords[first + j]
                    left, top = max(x, x0), max(y, y0)
                    right, bottom = (
                        min(x + 128, x0 + gt.shape[3]),
                        min(y + 128, y0 + gt.shape[2]),
                    )
                    if left < right and top < bottom:
                        native = training[
                            first + j, :, top - y : bottom - y, left - x : right - x
                        ]
                        scored = gt[
                            j, :, top - y0 : bottom - y0, left - x0 : right - x0
                        ]
                        if not np.array_equal(native, scored):
                            raise ValueError(
                                f"training target disagrees with evaluation in clip {i}, block {first + j + 1}"
                            )
                    seen = (
                        (xx + x0 >= x + 16)
                        & (xx + x0 < x + 112)
                        & (yy + y0 >= y + 16)
                        & (yy + y0 < y + 112)
                    )
                    for flag, area in [(True, seen), (False, ~seen)]:
                        mask = moved[j] & area[None]
                        writer.writerow(
                            (
                                i,
                                first + j + 1,
                                name,
                                int(flag),
                                mask.sum(),
                                errors[j][mask].sum(dtype=np.float64),
                            )
                        )


if __name__ == "__main__":
    main()
