"""Measure how much color correction the existing matching textures can offer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from compare_baked_material_reports import COVERAGE, METRICS, read_report
from diagnose_baked_color_affine import dev_bake_jobs
from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import file_digest, write_json


def segment_color_floor(first, second, target):
    """Find the attainable per-point L1 error along the sRGB blend segment."""
    delta = second - first
    breaks = np.zeros_like(delta)
    np.divide(target - first, delta, out=breaks, where=delta != 0)
    choices = np.column_stack(
        (np.zeros(len(first)), np.ones(len(first)), breaks.clip(0, 1))
    )
    residual = first[:, None] + choices[..., None] * delta[:, None] - target[:, None]
    return np.abs(residual).mean(axis=-1).min(axis=-1)


def measure(job):
    index, source, prior, baseline, candidate = job
    points, material = reference_material_surface(Asset(source), 28104 + index)
    colors, distance, _ = baked_surface_samples(
        [prior, baseline, candidate], points.astype(np.float32)
    )
    match = distance <= 0.025
    target = 255 * linear_to_srgb(material[match, :3])
    before, additive, radiometric = 255 * linear_to_srgb(np.stack(colors)[:, match])
    errors = np.abs(np.stack((before, additive, radiometric)) - target).mean(-1)
    old_floor = segment_color_floor(before, additive, target)
    new_floor = segment_color_floor(before, radiometric, target)
    delta = np.abs(additive - radiometric)
    changed = delta.max(-1) >= 1
    return {
        "asset": prior.stem,
        "coverage": float(match.mean()),
        "points": int(match.sum()),
        "mean_error": errors.mean(-1).tolist(),
        "changed_color_points": int(changed.sum()),
        "mae_of_change": float(delta.mean()),
        "prior_plus_additive_floor": float(old_floor.mean()),
        "prior_plus_radiometric_floor": float(new_floor.mean()),
        "best_of_three": float(errors.min(axis=0).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "baseline", "candidate", "verified", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output path and positive worker count")
    before, after = [read_report(path) for path in (args.baseline, args.candidate)]
    pair = json.loads(args.verified.read_text())
    if (
        not pair.get("verified_glb_pairs")
        or pair["assets"] != 50
        or len(before[1]) != 50
        or before[1].keys() != after[1].keys()
        or pair["baseline_variant"] != "projected-base-color"
        or before[0]["manifest_sha256"] != file_digest(args.dataset / "manifest.json")
        or [
            Path(pair[f"{side}_report"]).resolve() for side in ("baseline", "candidate")
        ]
        != [args.baseline.resolve(), args.candidate.resolve()]
    ):
        raise ValueError(
            "Expected strictly verified matching surface and texture settings"
        )
    directories = [
        args.baseline.parent / "field-base-color",
        args.baseline.parent / "projected-base-color",
        args.candidate.parent / "projected-base-color",
    ]
    jobs = [
        (*job, *(directory / job[2].name for directory in directories[1:]))
        for job in dev_bake_jobs(args.dataset, directories[0])
    ]
    if len(jobs) != 50:
        raise ValueError("Expected all 50 independent assets")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            name = row["asset"]
            archived = [
                before[1][name]["field-base-color"],
                before[1][name]["projected-base-color"],
                after[1][name]["projected-base-color"],
            ]
            if not np.allclose(
                row["mean_error"], [s[METRICS[0]] for s in archived], atol=1e-4, rtol=0
            ) or not np.allclose(
                row["coverage"], [s[COVERAGE] for s in archived], atol=1e-12, rtol=0
            ):
                raise ValueError(f"Could not reproduce GLB measurements for {name}")
            rows.append(row)
            if len(rows) % 10 == 0:
                print(json.dumps({"assets": len(rows)}), flush=True)
    scalar_keys = (
        "mae_of_change",
        "prior_plus_additive_floor",
        "prior_plus_radiometric_floor",
        "best_of_three",
    )
    samples = sum(row["points"] for row in rows)
    write_json(
        args.output,
        {
            "assets": len(rows),
            "matched_samples": samples,
            "fraction_with_a_channel_changed_by_at_least_one": sum(
                row["changed_color_points"] for row in rows
            )
            / samples,
            "mean_error": np.stack([row["mean_error"] for row in rows])
            .mean(axis=0)
            .tolist(),
            "mean_error_order": ["field", "additive", "radiometric"],
            "summary": {
                key: float(np.mean([row[key] for row in rows])) for key in scalar_keys
            },
            "color_selection_floor_uses_reference_color": True,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
