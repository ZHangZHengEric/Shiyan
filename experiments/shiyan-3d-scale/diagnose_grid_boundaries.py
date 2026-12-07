"""Measure voxel sampling and subvoxel boundary error against the reference mesh."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from trimesh.proximity import closest_point

from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset, stable_mesh_contains


CORNERS = np.array(list(product((0, 1), repeat=3)))
PROBE_BATCH = 16384


def sampled_contains(mesh, points):
    if len(points) <= PROBE_BATCH:
        return stable_mesh_contains(mesh, points)
    return np.concatenate(
        [
            stable_mesh_contains(mesh, points[start : start + PROBE_BATCH])
            for start in range(0, len(points), PROBE_BATCH)
        ]
    )


def grid_predictions(mesh, points, side, *, tetrahedral=False, bounds=None):
    if not len(points):
        empty = np.empty(0, dtype=bool)
        return empty, empty, empty
    lower, upper = (-1, 1) if bounds is None else bounds
    step = (upper - lower) / (side - 1)
    xyz = ((points - lower) / step).clip(0, side - 1)
    base = np.minimum(np.floor(xyz).astype(int), side - 2)
    offset = xyz - base
    if tetrahedral:
        order = np.argsort(-offset, axis=-1, kind="stable")
        sorted_offset = np.take_along_axis(offset, order, axis=-1)
        weights = -np.diff(sorted_offset, axis=-1, prepend=1.0, append=0.0)
        steps = np.array([4, 2, 1])[order]
        corners = CORNERS[np.cumsum(steps, axis=-1)]
        corners = np.concatenate((np.zeros_like(corners[:, :1]), corners), axis=1)
    else:
        weights = np.where(CORNERS, offset[:, None], 1 - offset[:, None]).prod(axis=-1)
        corners = CORNERS
    ijk = base[:, None] + corners
    keys = np.ravel_multi_index(ijk.reshape(-1, 3).T, (side,) * 3)
    unique, inverse = np.unique(keys, return_inverse=True)
    locations = np.column_stack(np.unravel_index(unique, (side,) * 3)) * step + lower
    inside = sampled_contains(mesh, locations)
    mapping = inverse.reshape(-1, weights.shape[1])
    signs = inside[mapping]
    occupied = (weights * signs).sum(axis=1) > 0.5
    mixed = signs.any(axis=1) & ~signs.all(axis=1)
    signed_occupied = occupied.copy()
    if mixed.any():
        boundary, indices = np.unique(mapping[mixed], return_inverse=True)
        corners = locations[boundary]
        distance = np.concatenate(
            [
                closest_point(mesh, corners[i : i + 128])[1]
                for i in range(0, len(corners), 128)
            ]
        )
        values = np.where(inside[boundary], distance, -distance)
        signed_occupied[mixed] = (
            values[indices.reshape(-1, weights.shape[1])] * weights[mixed]
        ).sum(axis=1) > 0
    return occupied, signed_occupied, mixed


def iou(predicted, expected):
    union = np.count_nonzero(predicted | expected)
    return np.count_nonzero(predicted & expected) / union if union else None


def measure(job):
    index, source, group, sides, probe_count, tetrahedral = job
    mesh = Asset(source).solid
    points = (
        np.random.default_rng(28104 + index)
        .uniform(-1, 1, (probe_count, 3))
        .astype(np.float32)
    )
    expected = sampled_contains(mesh, points)
    scores = {}
    for side in sides:
        # Points beyond these expanded bounds cannot touch an occupied grid corner.
        margin = 2 / (side - 1)
        lower, upper = mesh.bounds
        region = ((points >= lower - margin) & (points <= upper + margin)).all(axis=-1)
        binary, signed, mixed = grid_predictions(
            mesh, points[region], side, tetrahedral=tetrahedral
        )
        scores[str(side)] = {
            "binary_iou": iou(binary, expected[region]),
            "signed_iou": iou(signed, expected[region]),
            "false_negative_same_sign": int(
                (expected[region] & ~binary & ~mixed).sum()
            ),
            "false_negative_mixed": int((expected[region] & ~binary & mixed).sum()),
        }
    return {
        "asset": source.stem,
        "group": group,
        "probes_inside": int(expected.sum()),
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sides", type=int, nargs="+", default=(64, 128, 256))
    parser.add_argument("--per-group", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--probe-count", type=int, default=PROBE_BATCH)
    parser.add_argument("--tetrahedral", action="store_true")
    args = parser.parse_args()
    if min(args.sides) < 2 or min(args.workers, args.per_group, args.probe_count) < 1:
        parser.error(
            "use positive sample and worker counts and grid sizes of at least two"
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    original = json.loads((args.original / "manifest.json").read_text())
    original_train = {
        row["digest"] for row in original["assets"] if row["split"] == "train"
    }
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    groups = {name: [] for name in ("original_train", "added_train", "dev")}
    for index, row in enumerate(manifest["assets"]):
        digest = row["digest"]
        if row["split"] == "train":
            group = "original_train" if digest in original_train else "added_train"
        else:
            group = "dev"
        groups[group].append(
            (
                index,
                sources[digest],
                group,
                args.sides,
                args.probe_count,
                args.tetrahedral,
            )
        )
    if args.asset:
        requested = set(args.asset)
        jobs = [
            job for pool in groups.values() for job in pool if job[1].stem in requested
        ]
        if len(jobs) != len(requested) or {job[1].stem for job in jobs} != requested:
            parser.error("requested asset names must match the dataset one to one")
    else:
        rng = np.random.default_rng(626)
        jobs = [
            pool[i]
            for pool in groups.values()
            for i in rng.choice(
                len(pool), min(args.per_group, len(pool)), replace=False
            )
        ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(measure, jobs):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"evaluated": len(rows), "total": len(jobs)}), flush=True
                )
    summary = {}
    for group in groups:
        subset = [row for row in rows if row["group"] == group]
        if not subset:
            continue
        summary[group] = {}
        for side in args.sides:
            values = [row["scores"][str(side)] for row in subset]
            report = {"assets": len(values)}
            for key in ("binary_iou", "signed_iou"):
                ious = [row[key] for row in values if row[key] is not None]
                report[key] = {
                    "mean": mean(ious) if ious else None,
                    "meeting_0_9": sum(v >= 0.9 for v in ious),
                }
            for key in ("false_negative_same_sign", "false_negative_mixed"):
                report[key] = sum(row[key] for row in values)
            summary[group][str(side)] = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "reference_containment": CONTAINMENT_METHOD,
                "probe_count": args.probe_count,
                "interpolation": "tetrahedral" if args.tetrahedral else "trilinear",
                "summary": summary,
                "assets": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
