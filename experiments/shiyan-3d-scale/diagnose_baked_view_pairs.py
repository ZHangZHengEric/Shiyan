"""Measure exported GLB colors on the same reference surface across view counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import (
    baked_geometry_score,
    baked_surface_samples,
    reference_material_surface,
    reference_uniform_points,
)
from shiyan.three_d.assets import Asset, CONTAINMENT_METHOD, linear_to_srgb
from shiyan.three_d.data import write_json


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def material_errors(predicted, expected, matched):
    error = np.abs(predicted[:, 3:] - expected[:, 3:])
    channels = ("roughness", "metallic", "opacity", "transmission")
    metrics = {
        name: masked_mean(error[:, index], matched)
        for index, name in enumerate(channels)
    }
    metrics["nonopaque_opacity"] = masked_mean(
        error[:, 2], matched & (expected[:, 5] < 0.95)
    )
    metrics["transmitting_transmission"] = masked_mean(
        error[:, 3], matched & (expected[:, 6] > 0.05)
    )
    return metrics


def score_pair(job):
    index, source, digest, low_paths, high_paths, score_geometry = job
    label = f"{source.stem}-{digest[:8]}"
    try:
        reference_asset = Asset(source)
        surface, expected = reference_material_surface(reference_asset, 28104 + index)
        low, low_distance, _ = baked_surface_samples(
            low_paths, surface.astype(np.float32), all_material_channels=True
        )
        high, high_distance, _ = baked_surface_samples(
            high_paths, surface.astype(np.float32), all_material_channels=True
        )
    except ValueError as error:
        return {"asset": label, "error": str(error)}
    low_matches = low_distance <= 0.025
    high_matches = high_distance <= 0.025
    common = low_matches & high_matches
    added = high_matches & ~low_matches
    expected_rgb = linear_to_srgb(expected[:, :3])

    def errors(predicted):
        return 255 * np.abs(linear_to_srgb(predicted[:, :3]) - expected_rgb).mean(
            axis=-1
        )

    variants = []
    material = []
    for low_material, high_material in zip(low, high, strict=True):
        low_error = errors(low_material)
        high_error = errors(high_material)
        variants.append(
            {
                "low_on_its_surface": masked_mean(low_error, low_matches),
                "high_on_its_surface": masked_mean(high_error, high_matches),
                "low_on_shared_surface": masked_mean(low_error, common),
                "high_on_shared_surface": masked_mean(high_error, common),
                "high_on_added_surface": masked_mean(high_error, added),
                "improvement_on_shared_surface": masked_mean(
                    low_error - high_error, common
                ),
                "low_fraction_srgb_mae_16": float(
                    (low_matches & (low_error <= 16)).mean()
                ),
                "high_fraction_srgb_mae_16": float(
                    (high_matches & (high_error <= 16)).mean()
                ),
            }
        )
        material.append(
            {
                "low": material_errors(low_material, expected, common),
                "high": material_errors(high_material, expected, common),
            }
        )
    result = {
        "asset": label,
        "digest": digest,
        "coverage": {
            "low": float(low_matches.mean()),
            "high": float(high_matches.mean()),
            "common": float(common.mean()),
            "added": float(added.mean()),
            "lost": float((low_matches & ~high_matches).mean()),
        },
        "color": variants,
        "material": material,
        "material_shared_surface_samples": {
            "all": int(common.sum()),
            "nonopaque": int((common & (expected[:, 5] < 0.95)).sum()),
            "transmitting": int((common & (expected[:, 6] > 0.05)).sum()),
        },
    }
    if score_geometry:
        points = reference_uniform_points(np.random.default_rng(28104 + index))
        inside = reference_asset.contains(points)
        result["geometry"] = {
            name: baked_geometry_score(paths[0], points, inside)
            for name, paths in (("low", low_paths), ("high", high_paths))
        }
    return result


def aggregate(rows):
    summary = {}
    for field in rows[0]:
        values = [row[field] for row in rows if row[field] is not None]
        summary[field] = mean(values) if values else None
    return summary


def shared_color_gains(rows, calibrations):
    rng = np.random.default_rng(9251)
    result = {}
    for index, name in enumerate(calibrations):
        deltas = np.array(
            [
                row["color"][index]["improvement_on_shared_surface"]
                for row in rows
                if row["color"][index]["improvement_on_shared_surface"] is not None
            ]
        )
        if not len(deltas):
            continue
        means = rng.choice(deltas, size=(5000, len(deltas)), replace=True).mean(axis=1)
        result[name] = {
            "assets_with_shared_surface": len(deltas),
            "assets_with_lower_error_at_high_view_count": int((deltas > 0).sum()),
            "mean_srgb_mae_reduction": float(deltas.mean()),
            "asset_paired_ci95": np.quantile(means, (0.025, 0.975)).tolist(),
        }
    return result


def geometry_summary(rows, views):
    summary = {}
    for count, key in zip(views, ("low", "high"), strict=True):
        meshes = [row["geometry"][key] for row in rows]
        iou = [
            mesh["uniform_iou"] for mesh in meshes if mesh["uniform_iou"] is not None
        ]
        target = 0.7 if count == 1 else 0.9
        summary[str(count)] = {
            "assets": len(meshes),
            "watertight": sum(mesh["watertight"] for mesh in meshes),
            "scored": len(iou),
            "mean_uniform_iou": mean(iou) if iou else None,
            "meeting_target": sum(value >= target for value in iou),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bakes", type=Path, required=True)
    parser.add_argument("--calibration", nargs="+", required=True)
    parser.add_argument(
        "--high-calibration",
        nargs="+",
        help="Calibration names for the higher view count, in --calibration order",
    )
    parser.add_argument("--views", type=int, nargs=2, default=[1, 8])
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument(
        "--score-geometry", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    low, high = args.views
    high_calibration = args.high_calibration or args.calibration
    if (
        not 1 <= low < high <= 8
        or args.workers < 1
        or len(set(args.calibration)) != len(args.calibration)
        or len(high_calibration) != len(args.calibration)
        or any(
            name in {"", ".", ".."} or Path(name).name != name
            for name in (*args.calibration, *high_calibration)
        )
        or args.output.exists()
    ):
        parser.error(
            "use increasing view counts, one high calibration per distinct low "
            "calibration, valid calibration names, workers, and a new output"
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs, missing = [], []
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != args.split:
            continue
        digest = row["digest"]
        source = sources[digest]
        label = f"{source.stem}-{digest[:8]}"
        low_paths, high_paths = (
            [
                args.bakes / f"views-{count}" / name / f"{label}.glb"
                for name in calibrations
            ]
            for count, calibrations in (
                (low, args.calibration),
                (high, high_calibration),
            )
        )
        if all(path.is_file() for path in (*low_paths, *high_paths)):
            jobs.append(
                (index, source, digest, low_paths, high_paths, args.score_geometry)
            )
        else:
            missing.append(label)
    if not jobs or (missing and not args.allow_incomplete):
        parser.error(
            f"paired exports available for {len(jobs)} assets, missing for {len(missing)}"
        )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(score_pair, jobs))
    scored = [row for row in rows if "color" in row]
    report = {
        "views": args.views,
        "bakes": str(args.bakes),
        "split": args.split,
        "high_calibration_by_low": dict(zip(args.calibration, high_calibration)),
        "assets_expected": len(jobs) + len(missing),
        "assets_scored": len(scored),
        "missing": missing,
        "coverage": aggregate([row["coverage"] for row in scored]) if scored else None,
        "color": {
            name: aggregate([row["color"][index] for row in scored])
            for index, name in enumerate(args.calibration)
        }
        if scored
        else {},
        "shared_color_gains": shared_color_gains(scored, args.calibration),
        "rows": rows,
    }
    if args.score_geometry:
        report["geometry"] = geometry_summary(scored, args.views)
        report["reference_containment"] = CONTAINMENT_METHOD
    if scored:
        report["material_shared_surface_samples"] = {
            key: sum(row["material_shared_surface_samples"][key] for row in scored)
            for key in scored[0]["material_shared_surface_samples"]
        }
        report["material_mae_on_shared_surface"] = {
            name: {
                view: aggregate([row["material"][index][side] for row in scored])
                for view, side in zip(
                    map(str, args.views), ("low", "high"), strict=True
                )
            }
            for index, name in enumerate(args.calibration)
        }
    write_json(args.output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("rows", "missing")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
