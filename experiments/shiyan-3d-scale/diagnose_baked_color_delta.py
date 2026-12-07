"""Measure where an actual GLB color change helps on a shared atlas."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from compare_baked_material_reports import read_report
from diagnose_baked_color_affine import dev_bake_jobs
from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import write_json


def measure(job):
    index, source, baseline, candidate = job
    asset = Asset(source)
    surface, truth = reference_material_surface(asset, 28104 + index)
    samples, distance, _ = baked_surface_samples(
        [baseline, candidate], surface.astype(np.float32), all_material_channels=True
    )
    valid = distance <= 0.025
    before, after = linear_to_srgb(np.stack(samples)[:, valid, :3]) * 255
    expected = linear_to_srgb(truth[valid, :3]) * 255
    errors = np.stack(
        [
            np.abs(before - expected).mean(axis=-1),
            np.abs(after - expected).mean(axis=-1),
        ]
    )
    changed = np.abs(after - before).max(axis=-1) >= 1
    brightness = expected.mean(axis=-1)
    groups = {
        "changed": changed,
        "dark_changed": changed & (brightness < 51),
        "midrange_changed": changed & (brightness >= 51) & (brightness <= 204),
        "bright_changed": changed & (brightness > 204),
    }
    return {
        "asset": baseline.stem,
        "matched_samples": int(valid.sum()),
        "mean_srgb_errors": errors.mean(axis=1).tolist(),
        "groups": {
            name: {
                "samples": int(mask.sum()),
                "srgb_error_sums": errors[:, mask]
                .sum(axis=1, dtype=np.float64)
                .tolist(),
            }
            for name, mask in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "baseline", "candidate", "verified-pair", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pair = json.loads(args.verified_pair.read_text())
    paths = [args.baseline, args.candidate]
    reports = [read_report(path) for path in paths]
    rows_left, rows_right = (report[1] for report in reports)
    if (
        args.output.exists()
        or args.workers < 1
        or "verified_glb_pairs" not in pair
        or args.variant not in pair["candidates"]
        or pair["assets"] != len(rows_left)
        or rows_left.keys() != rows_right.keys()
        or [
            Path(pair[f"{side}_report"]).resolve() for side in ("baseline", "candidate")
        ]
        != [path.resolve() for path in paths]
    ):
        parser.error("use the matching strictly verified atlas pair and a new output")

    baseline = args.baseline.parent / pair["baseline_variant"]
    candidate = args.candidate.parent / args.variant
    jobs = [
        (*job, candidate / job[2].name) for job in dev_bake_jobs(args.dataset, baseline)
    ]
    if {job[2].stem for job in jobs} != rows_left.keys():
        parser.error("reference assets differ from the verified bake manifest")
    measured = []
    metric = "baked_srgb_mae_255_on_matches"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            name = row["asset"]
            expected = [
                rows_left[name][pair["baseline_variant"]][metric],
                rows_right[name][args.variant][metric],
            ]
            if not np.allclose(row["mean_srgb_errors"], expected, atol=1e-4, rtol=0):
                raise ValueError(f"Archived surface measurements differ for {name}")
            measured.append(row)
            if len(measured) % 10 == 0:
                print(
                    json.dumps({"processed": len(measured), "total": len(jobs)}),
                    flush=True,
                )

    total = sum(row["matched_samples"] for row in measured)
    summary = {}
    for name in measured[0]["groups"]:
        group = [row["groups"][name] for row in measured]
        count = sum(row["samples"] for row in group)
        errors = np.array([row["srgb_error_sums"] for row in group]).sum(axis=0)
        summary[name] = {
            "samples": count,
            "fraction_of_matched_surface_probes": count / total,
            "baseline_and_candidate_srgb_mae": (errors / count).tolist()
            if count
            else None,
        }
    write_json(
        args.output,
        {
            "assets": len(measured),
            "matched_samples": total,
            "summary": summary,
            "rows": measured,
        },
    )


if __name__ == "__main__":
    main()
