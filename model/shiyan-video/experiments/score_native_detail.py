"""Report original-edge width, grid error and flicker for paired, unmodified training outputs."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from profile_train_edges import luminance, measure, select_edges


def sequence_errors(rgb, output, origin):
    err = output.astype("f") - rgb.astype("f")
    gt = rgb.astype("f")
    moved = np.abs(np.diff(gt.mean(-1), axis=0)) >= 5
    static = np.max(np.abs(np.diff(gt, axis=0)), axis=-1) <= 2
    within = np.arange(1, len(gt)) % 4 != 0
    dt2 = np.square(np.diff(err, axis=0)).mean(-1)
    stats = {}
    for name, select in [("inside", within), ("boundary", ~within)]:
        valid = static[select]
        stats[name + "_time_sse"] = dt2[select][valid].sum(dtype="d")
        stats[name + "_time_n"] = int(valid.sum())
    mask = moved[within]
    stats["motion_n"] = int(mask.sum())
    stats["motion_sse"] = np.square(err[1:][within]).mean(-1)[mask].sum(dtype="d")
    for axis, offset in [(1, origin[1]), (2, origin[0])]:
        de = np.abs(np.diff(err[1:][within], axis=axis)).mean(-1)
        m = np.take(mask, np.arange(1, mask.shape[axis]), axis=axis)
        a = np.arange(1, mask.shape[axis]) + offset
        for label, region in [("grid", a % 16 == 0), ("interior", a % 16 != 0)]:
            valid = np.compress(region, m, axis=axis)
            stats[label + "_n"] = stats.get(label + "_n", 0) + int(valid.sum())
            stats[label + "_error"] = stats.get(label + "_error", 0) + np.compress(
                region, de, axis=axis
            )[valid].sum(dtype="d")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("methods", nargs="+", help="name=directory:key")
    args = p.parse_args()
    specs = json.loads(args.panels.read_text())
    methods = [("original", args.source, "original"), ("codec", args.source, "codec")]
    for entry in args.methods:
        name, other = entry.split("=", 1)
        folder, key = other.rsplit(":", 1)
        methods.append((name, Path(folder), key))
    stats = {
        name: dict(width=[], reference=[], gain=[], found=[], errors={})
        for name, _, _ in methods
    }
    for i, spec in enumerate(specs):
        f = f"clip-{i}.npz"
        with np.load(args.source / f) as src:
            real = src["original"]
        origin = tuple(
            round(v * u) for v, u in zip(spec["relative_box"][:2], (1024, 576))
        )
        selected = select_edges(real)
        for name, folder, key in methods:
            with np.load(folder / f) as src:
                out = src[key]
                if "original" in src and not np.array_equal(real, src["original"]):
                    raise ValueError(f"original mismatch {name} clip {i}")
            res = stats[name]
            measure1 = measure(luminance(out), selected)
            for k, x in zip(("width", "reference", "gain", "found"), measure1):
                res[k].extend(x)
            es = res["errors"]
            for k, v in sequence_errors(real, out, origin).items():
                es[k] = es.get(k, 0) + v
    with args.output.open("w", newline="") as f:
        t = csv.writer(f, delimiter="\t", lineterminator="\n")
        t.writerow(
            [
                "method",
                "edge_profiles",
                "edge_recovered_fraction",
                "edge_width_px",
                "matched_source_width_px",
                "motion_psnr_u8_db",
                "grid_error_u8",
                "interior_error_u8",
                "static_flicker_in_block_u8",
                "static_flicker_across_blocks_u8",
            ]
        )
        for k, s in stats.items():
            e = s["errors"]
            db = (
                -10 * math.log10(e["motion_sse"] / e["motion_n"] / 255**2)
                if e["motion_sse"]
                else float("inf")
            )
            vals = [
                np.mean(s["found"]),
                np.median(s["width"]),
                np.median(s["reference"]),
                db,
                e["grid_error"] / e["grid_n"],
                e["interior_error"] / e["interior_n"],
                *(
                    math.sqrt(e[z + "_time_sse"] / e[z + "_time_n"])
                    for z in ("inside", "boundary")
                ),
            ]
            t.writerow([k, len(s["found"]), *[round(v, 6) for v in vals]])


if __name__ == "__main__":
    main()
