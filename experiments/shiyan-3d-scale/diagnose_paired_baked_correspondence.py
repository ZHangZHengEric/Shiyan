"""Measure texture errors on shared surfaces with and without stable color correspondence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from compare_baked_material_reports import COVERAGE, read_report
from diagnose_baked_color_affine import bake_jobs
from diagnose_baked_color_correspondence import color_error, return_colors
from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import write_json


def measure(job):
    index, source, baseline, candidate = job
    reference = Asset(source)
    points, materials = reference_material_surface(reference, 28104 + index)
    expected = materials[:, :3]
    before, after = [
        baked_surface_samples([bake], points.astype(np.float32))
        for bake in (baseline, candidate)
    ]
    samples = [entry[0][0] for entry in (before, after)]
    errors = np.stack([color_error(sample, expected) for sample in samples])
    matched = np.stack([entry[1] <= 0.025 for entry in (before, after)])
    common = matched.all(axis=0)

    def statistics(mask):
        return (
            {
                "points": int(mask.sum()),
                "baked_srgb_mae": errors[:, mask].mean(axis=1).tolist(),
            }
            if mask.any()
            else None
        )

    groups = {"common": statistics(common)}
    if common.any():
        rematched = np.stack(
            [return_colors(reference, entry[2][common])[1] for entry in (before, after)]
        )
        round_trip = np.stack([color_error(rgb, expected[common]) for rgb in rematched])
        on_rematched = np.stack(
            [
                color_error(sample[common], rgb)
                for sample, rgb in zip(samples, rematched, strict=True)
            ]
        )
        stable = (round_trip <= 4).all(axis=0)
        common_indices = np.flatnonzero(common)
        for label, selection in (
            ("stable_reference_color", stable),
            ("other_common", ~stable),
        ):
            mask = np.zeros_like(common)
            mask[common_indices[selection]] = True
            groups[label] = statistics(mask)
        groups["common"].update(
            reference_round_trip_srgb_mae=round_trip.mean(axis=1).tolist(),
            baked_to_rematched_srgb_mae=on_rematched.mean(axis=1).tolist(),
        )
    return {
        "asset": baseline.stem,
        "reference_points": len(points),
        "coverage": matched.mean(axis=1).tolist(),
        "baked_srgb_mae_on_each_surface": [
            float(e[m].mean()) for e, m in zip(errors, matched, strict=True)
        ],
        "groups": groups,
    }


def summarize(rows):
    result = {}
    for group_name in ("common", "stable_reference_color", "other_common"):
        group = [row["groups"].get(group_name) for row in rows]
        group = [entry for entry in group if entry is not None]
        if not group:
            continue
        means = {}
        sample = np.random.default_rng(3821).integers(
            len(group), size=(4000, len(group))
        )
        for metric in group[0].keys() - {"points"}:
            pairs = np.array([entry[metric] for entry in group])
            delta = pairs[:, 1] - pairs[:, 0]
            means[metric] = {
                "paired_means": pairs.mean(axis=0).tolist(),
                "paired_delta_95pct": np.quantile(
                    delta[sample].mean(axis=1), (0.025, 0.975)
                ).tolist(),
            }
        result[group_name] = {
            "assets": len(group),
            "points": sum(entry["points"] for entry in group),
            "metrics": means,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "baseline", "candidate", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--variant", default="photo-surface-projection")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--views", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new report and positive worker count")
    manifests = [
        read_report(path, split=args.split) for path in (args.baseline, args.candidate)
    ]
    before, after = [report for report, _, _ in manifests]
    scores = [rows for _, rows, _ in manifests]
    settings = (
        "manifest_sha256",
        "views",
        "view_source",
        "render_order",
        "render_views",
        "resolution",
        "texture_size",
        "atlas_face_group_size",
        "mesh_extraction",
        "marching_field_shift",
        "appearance",
        "reference_pbr",
        "calibrations",
        "photo_surface_calibration",
        "photo_surface_checkpoint",
        "projection_pose_checkpoint",
    )
    assert all(before.get(key) == after.get(key) for key in settings)
    assert before["views"] == args.views and before["geometry"] != after["geometry"]
    digest = sha256((args.dataset / "manifest.json").read_bytes()).hexdigest()
    assert before["manifest_sha256"] == digest
    baseline = args.baseline.parent / args.variant
    candidate = args.candidate.parent / args.variant
    jobs = [
        (*job, candidate / job[2].name)
        for job in bake_jobs(args.dataset, baseline, split=args.split)
    ]
    assert (
        len(jobs) == 50
        and {job[2].stem for job in jobs} == scores[0].keys() == scores[1].keys()
    )
    checked = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            expected = [s[row["asset"]][args.variant] for s in scores]
            for key, metric, tolerance in (
                ("coverage", COVERAGE, 1e-12),
                (
                    "baked_srgb_mae_on_each_surface",
                    "baked_srgb_mae_255_on_matches",
                    0.0001,
                ),
            ):
                archived = [entry[metric] for entry in expected]
                if not np.allclose(row[key], archived, atol=tolerance, rtol=0):
                    raise ValueError(
                        f"{row['asset']} {key}: measured {row[key]}, archived {archived}"
                    )
            checked.append(row)
            if len(checked) % 10 == 0:
                print(
                    json.dumps({"checked": len(checked), "assets": len(jobs)}),
                    flush=True,
                )
    write_json(
        args.output,
        {
            "assets": len(checked),
            "split": args.split,
            "views": args.views,
            "manifest_sha256": digest,
            "reference_assisted_measurements": True,
            "geometries": [before["geometry"], after["geometry"]],
            "variant": args.variant,
            "stable_reference_color_cutoff_srgb_mae_255": 4,
            "summary": summarize(checked),
            "rows": checked,
        },
    )


if __name__ == "__main__":
    main()
