"""Measure color differences caused by round-trip nearest-surface matching."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
import trimesh

from diagnose_baked_color_affine import dev_bake_jobs
from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import write_json


def color_error(observed, truth):
    return 255 * np.abs(linear_to_srgb(observed) - linear_to_srgb(truth)).mean(axis=1)


def return_colors(reference, positions):
    locations, colors = [], []
    for start in range(0, len(positions), 128):
        closest, _, faces = reference.mesh.nearest.on_surface(
            positions[start : start + 128]
        )
        weights = trimesh.triangles.points_to_barycentric(
            reference.mesh.triangles[faces], closest
        )
        locations.append(closest)
        colors.append(reference.materials_at(faces, weights)[:, :3])
    return np.concatenate(locations), np.concatenate(colors)


def measure(job):
    index, source, exported = job
    reference = Asset(source)
    points, truth = reference_material_surface(reference, 28104 + index)
    baked, distance, exported_points = baked_surface_samples(
        [exported], points.astype(np.float32)
    )
    matched = distance <= 0.025
    if not matched.any():
        raise ValueError(f"no matched surface for {source.stem}")
    returned, reference_rgb = return_colors(reference, exported_points[matched])
    expected = truth[matched, :3]
    predicted = baked[0][matched]
    baked_error = color_error(predicted, expected)
    round_trip_error = color_error(reference_rgb, expected)
    rematched_error = color_error(predicted, reference_rgb)
    displacement = np.linalg.norm(returned - points[matched], axis=1)
    return {
        "asset": source.stem,
        "matched": int(matched.sum()),
        "total": len(matched),
        "baked_srgb_mae": float(baked_error.mean()),
        "round_trip_reference_srgb_mae": float(round_trip_error.mean()),
        "baked_to_rematched_reference_srgb_mae": float(rematched_error.mean()),
        "round_trip_error_over_16": float((round_trip_error > 16).mean()),
        "round_trip_point_displacement": float(displacement.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "bakes", "baseline", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = dev_bake_jobs(args.dataset, args.bakes)
    if not jobs or args.output.exists() or args.workers < 1:
        parser.error(
            "use a complete held-out cohort, positive workers and a new report"
        )
    baseline = json.loads(args.baseline.read_text())
    expected = {row["asset"]: row for row in baseline["rows"]}
    if expected.keys() != {source.stem for _, source, _ in jobs}:
        parser.error(
            "the reference report and exported GLBs must cover the same assets"
        )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            before = expected[row["asset"]]
            if any(row[k] != before[k] for k in ("matched", "total")) or not np.isclose(
                row["baked_srgb_mae"], before["srgb_mae"]["baseline"], atol=0.00002
            ):
                raise ValueError(f"could not reproduce baked score for {row['asset']}")
            rows.append(row)
            if len(rows) % 10 == 0:
                print(
                    json.dumps({"scored": len(rows), "expected": len(jobs)}), flush=True
                )
    summary = {
        key: mean(row[key] for row in rows)
        for key in rows[0]
        if key not in ("asset", "matched", "total")
    }
    result = {
        "assets": len(rows),
        "reference_assisted": True,
        "matched_reference_fraction": mean(
            row["matched"] / row["total"] for row in rows
        ),
        "summary": summary,
        "rows": rows,
    }
    write_json(args.output, result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
