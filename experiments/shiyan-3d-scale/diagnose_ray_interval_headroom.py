"""Compare silhouette, front-depth and front/back limits on fixed reference probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np

import evaluate
from diagnose_silhouettes import camera_basis
from diagnose_view_spread import cached_assets
from shiyan.three_d import ASSET_RADIUS
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import write_json


def exclusions(mesh, points, dimensions, camera):
    origin, forward, right, up = camera_basis(camera)
    rays = points - origin
    depth = rays @ forward
    width, height = dimensions
    pitch = 0.9 / min(width, height)
    in_view = (
        (depth > 0)
        & (np.abs(rays @ right) < depth * pitch * width / 2)
        & (np.abs(rays @ up) < depth * pitch * height / 2)
    )
    indices = np.flatnonzero(in_view)
    first = np.full(len(points), np.inf)
    last = np.full(len(points), -np.inf)
    for start in range(0, len(indices), 1024):
        active = indices[start : start + 1024]
        directions = rays[active]
        hits, matched, _ = mesh.ray.intersects_location(
            np.broadcast_to(origin, directions.shape), directions, multiple_hits=True
        )
        coordinate = (hits - origin) @ forward
        np.minimum.at(first, active[matched], coordinate)
        np.maximum.at(last, active[matched], coordinate)
    hit = np.isfinite(first)
    missing_silhouette = in_view & ~hit
    before_surface = in_view & (depth < first - 0.004)
    after_object = hit & (depth > last + 0.004)
    return hit, missing_silhouette, before_surface, before_surface | after_object


def measure(job):
    name, source, cache = job
    points, truth, count, _, _, (_, _, dimensions, cameras) = evaluate.read_reference(
        cache
    )
    points, truth = points[:count], truth[:count]
    if not truth.any():
        raise ValueError(f"asset {name} has no occupied reference probes")
    mesh = Asset(source).solid
    order = np.random.default_rng(114).permutation(8)
    masks = np.stack(
        [exclusions(mesh, points, dimensions[i], cameras[i]) for i in order]
    )
    bounded = np.abs(points).max(axis=-1) <= ASSET_RADIUS + 0.05
    scores = {}
    for views in (1, 2, 4, 8):
        observed, *pruning = masks[:views].any(axis=0)
        methods = {}
        for label, exclude in zip(
            ("silhouette", "front", "interval"), pruning, strict=True
        ):
            used = bounded & observed & ~exclude
            union = (used | truth).sum()
            methods[label] = {
                "iou": float((used & truth).sum() / union),
                "false_occupied": int((used & ~truth).sum()),
                "missed_occupied": int((~used & truth).sum()),
            }
        scores[str(views)] = methods
    return {"asset": name, "reference_inside": int(truth.sum()), "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output and positive workers")
    prepared = json.loads((args.dataset / "preparation.json").read_text())["sources"]
    paths = {Path(row["path"]).stem: Path(row["path"]) for row in prepared}
    jobs = [
        (name, paths[name], cache)
        for name, cache in cached_assets(args.dataset, args.split, args.reference_cache)
    ]
    if not jobs or not all(path.is_file() for _, _, path in jobs):
        parser.error(
            "a nonempty split with a complete held-out render cache is required"
        )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"measured": len(rows), "total": len(jobs)}), flush=True
                )
    results = {}
    for count in ("1", "2", "4", "8"):
        results[count] = {}
        for method in ("silhouette", "front", "interval"):
            gathered = [row["scores"][count][method] for row in rows]
            results[count][method] = {
                "mean_iou": mean(x["iou"] for x in gathered),
                "passing": sum(
                    x["iou"] >= (0.7 if count == "1" else 0.9) for x in gathered
                ),
                "false_occupied": sum(x["false_occupied"] for x in gathered),
                "missed_occupied": sum(x["missed_occupied"] for x in gathered),
            }
    write_json(
        args.output,
        {
            "assets": len(rows),
            "uses_reference_mesh_and_cameras": True,
            "summary": results,
            "rows": rows,
        },
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
