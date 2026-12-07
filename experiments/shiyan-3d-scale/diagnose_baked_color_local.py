"""Measure how much spatially coherent RGB error remains on exported GLBs."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_baked_material_reports import COVERAGE, read_report
from diagnose_baked_color_affine import affine_fit, dev_bake_jobs
from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import file_digest, write_json


VARIANTS = (
    "archived",
    "global_affine",
    "local_on_reference",
    "local_on_export",
    "local_on_export_rgb_weighted",
)


def local_residual(fit, score, fit_rgb, score_rgb, residual, *, guide_rgb=False):
    count = min(8, len(fit))
    distance, indices = cKDTree(fit).query(score, k=count)
    distance = distance.reshape(len(score), count)
    indices = indices.reshape(len(score), count)
    weight = np.exp(-0.5 * (distance / 0.025) ** 2)
    weight[distance > 0.075] = 0
    if guide_rgb:
        difference = fit_rgb[indices] - score_rgb[:, None]
        weight *= np.exp(-0.5 * (difference**2).mean(axis=-1) / 0.16**2)
    total = weight.sum(axis=-1, keepdims=True)
    estimate = (residual[indices] * weight[..., None]).sum(axis=1)
    return estimate / np.maximum(total, 1e-8), distance[:, 0]


def measure(job):
    index, source, exported = job
    asset = Asset(source)
    fit_xyz, fit_labels = reference_material_surface(asset, 101727 + index)
    score_xyz, score_labels = reference_material_surface(asset, 28104 + index)
    xyz = np.concatenate((fit_xyz, score_xyz)).astype(np.float32)
    (observed,), distance, closest = baked_surface_samples((exported,), xyz)
    valid_fit = distance[: len(fit_xyz)] <= 0.025
    valid_score = distance[len(fit_xyz) :] <= 0.025
    if valid_fit.sum() < 32 or not valid_score.any():
        raise ValueError(f"too few matched samples for {source.stem}")
    fit_rgb = linear_to_srgb(observed[: len(fit_xyz)][valid_fit])
    score_rgb = linear_to_srgb(observed[len(fit_xyz) :][valid_score])
    expected_fit = linear_to_srgb(fit_labels[valid_fit, :3])
    expected_score = linear_to_srgb(score_labels[valid_score, :3])
    matrix = affine_fit(fit_rgb, expected_fit)
    calibrated = np.clip(
        np.column_stack((score_rgb, np.ones(len(score_rgb)))) @ matrix, 0, 1
    )
    residual = expected_fit - fit_rgb
    fit_export = closest[: len(fit_xyz)][valid_fit]
    score_export = closest[len(fit_xyz) :][valid_score]
    reference_local, _ = local_residual(
        fit_xyz[valid_fit], score_xyz[valid_score], fit_rgb, score_rgb, residual
    )
    export_local, nearest = local_residual(
        fit_export, score_export, fit_rgb, score_rgb, residual
    )
    guided_local, _ = local_residual(
        fit_export, score_export, fit_rgb, score_rgb, residual, guide_rgb=True
    )
    candidates = np.stack(
        (
            score_rgb,
            calibrated,
            score_rgb + reference_local,
            score_rgb + export_local,
            score_rgb + guided_local,
        )
    )
    errors = 255 * np.abs(candidates.clip(0, 1) - expected_score).mean(axis=-1)
    difficult = errors[0] > 32
    return {
        "asset": exported.stem,
        "fit_matched": int(valid_fit.sum()),
        "matched": int(valid_score.sum()),
        "reference_samples": int(len(valid_score)),
        "covered_by_export_neighbors": int((nearest <= 0.075).sum()),
        "mae": errors.mean(axis=1, dtype=np.float64).tolist(),
        "joint_position_and_color_16": (
            (errors <= 16).sum(axis=1) / len(valid_score)
        ).tolist(),
        "high_error_samples": int(difficult.sum()),
        "high_error_sum": errors[:, difficult].sum(axis=1, dtype=np.float64).tolist(),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dataset", "report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    archived, source_rows, variants = read_report(args.report)
    if (
        args.variant not in variants
        or archived["views"] != 8
        or archived["manifest_sha256"] != file_digest(args.dataset / "manifest.json")
        or args.workers < 1
        or args.output.exists()
    ):
        parser.error("use a complete eight-view dev bake and a new report path")
    jobs = dev_bake_jobs(args.dataset, args.report.parent / args.variant)
    if len(jobs) != 50 or {p.stem for _, _, p in jobs} != source_rows.keys():
        parser.error("baked assets must exactly cover the 50 independent references")

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            baseline = source_rows[row["asset"]][args.variant]
            if (
                abs(row["mae"][0] - baseline["baked_srgb_mae_255_on_matches"]) > 1e-4
                or abs(row["matched"] / row["reference_samples"] - baseline[COVERAGE])
                > 1e-8
            ):
                raise ValueError(f"archived readback differs for {row['asset']}")
            rows.append(row)
            if len(rows) % 5 == 0:
                print(json.dumps({"verified_assets": len(rows)}), flush=True)

    mae = np.array([row["mae"] for row in rows])
    joint = np.array([row["joint_position_and_color_16"] for row in rows])
    high_count = sum(row["high_error_samples"] for row in rows)
    high_errors = np.array([row["high_error_sum"] for row in rows]).sum(axis=0)
    draw = np.random.default_rng(8145).integers(len(rows), size=(4000, len(rows)))
    intervals = np.quantile(
        (mae - mae[:, :1])[draw].mean(axis=1), (0.025, 0.975), axis=0
    )
    report = {
        "assets": len(rows),
        "archive": str(args.report),
        "variant": args.variant,
        "reference_color_used_only_for_diagnostic": True,
        "fit_and_scoring_seed_start": [101727, 28104],
        "matched_fit_samples": sum(row["fit_matched"] for row in rows),
        "matched_scoring_samples": sum(row["matched"] for row in rows),
        "export_neighbor_support": sum(
            row["covered_by_export_neighbors"] for row in rows
        ),
        "high_error_samples": high_count,
        "variants": {
            name: {
                "mean_srgb_mae": float(mae[:, i].mean()),
                "paired_delta_95pct": intervals[:, i].tolist(),
                "joint_position_and_color_16": float(joint[:, i].mean()),
                "prior_high_error_group_mae": float(high_errors[i] / high_count),
            }
            for i, name in enumerate(VARIANTS)
        },
        "rows": rows,
    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
