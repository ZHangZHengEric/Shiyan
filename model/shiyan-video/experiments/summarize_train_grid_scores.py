"""Pool the measured RGB error over the same decoded training frames from all shards."""

import argparse
import csv
import json
import math
from pathlib import Path


def read_records(folder):
    paths = sorted(folder.glob("record-*.json"))
    if len(paths) != 50:
        raise ValueError(f"{folder} has {len(paths)} of 50 training recordings")
    records = [json.loads(path.read_text()) for path in paths]
    if len({r["file"] for r in records}) != len(paths):
        raise ValueError(f"duplicate recording in {folder}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    with args.output.open("w", newline="") as stream:
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(
            (
                "evaluation",
                "method",
                "recordings",
                "blocks",
                "pixels",
                "motion_pixels",
                "motion_psnr_db",
                "full_psnr_db",
                "grid_edge_error",
                "interior_edge_error",
                "edge_peak_ratio",
            )
        )
        for folder in args.folders:
            records = read_records(folder)
            totals = {k: sum(r[k] for r in records) for k in records[0] if k != "file"}
            expected = 850 if folder.name == "score-subset-local" else 32350
            if totals["blocks"] != expected:
                raise ValueError(f"{folder}: expected {expected} later blocks")
            for k in sorted(totals):
                if not k.endswith("_motion_sse"):
                    continue
                name = k.removesuffix("_motion_sse")
                psnr = -10 * math.log10(totals[k] / totals["motion_pixels"])
                full = -10 * math.log10(totals[name + "_sse"] / totals["pixels"])
                on = totals[name + "_grid_on_abs"] / totals["boundary_edges"]
                off = totals[name + "_grid_off_abs"] / totals["away_edges"]
                peak = totals[name + "_edge_peak_sum"] / totals["real_edge_peak_sum"]
                out.writerow(
                    (
                        folder.name,
                        name,
                        len(records),
                        expected,
                        totals["pixels"],
                        totals["motion_pixels"],
                        *(f"{x:.6f}" for x in (psnr, full, on, off, peak)),
                    )
                )


if __name__ == "__main__":
    main()
