"""Compare low-resolution shape lattices in world and object coordinates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from trimesh.proximity import closest_point

from evaluate import occupancy_iou, reference_uniform_points
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import write_json
from shiyan.three_d.mesh_head import sample_deformed_tetrahedra


def truth_at(asset, world):
    return np.concatenate(
        [
            asset.contains(chunk)
            for chunk in np.array_split(world, max(1, (len(world) + 65535) // 65536))
        ]
    )


def reference_lattice(asset, resolution, minimum, maximum):
    axis = torch.linspace(-1, 1, resolution)
    local = (
        torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
        .reshape(-1, 3)
        .numpy()
    )
    center = (minimum + maximum) / 2
    half_span = (maximum - minimum) / 2
    spacing = 2 / (resolution - 1)
    world = center + local * half_span
    # A one-cell halo includes all tetrahedra that can intersect the reference.
    inside_halo = (
        (world >= asset.solid.bounds[0] - spacing * half_span)
        & (world <= asset.solid.bounds[1] + spacing * half_span)
    ).all(axis=1)
    mesh = asset.solid.copy()
    mesh.vertices = (mesh.vertices - center) / half_span
    coordinates = local[inside_halo]
    distance = np.concatenate(
        [
            closest_point(mesh, coordinates[i : i + 128])[1]
            for i in range(0, len(coordinates), 128)
        ]
    )
    inside = truth_at(asset, world[inside_halo])
    logits = np.full(len(local), -spacing, dtype=np.float32)
    logits[inside_halo] = np.where(inside, distance, -distance).clip(-spacing, spacing)
    return torch.from_numpy(logits).reshape(1, resolution, resolution, resolution)


def score_job(task):
    index, source, resolutions, probe_count, expected, predicted_boxes = task
    torch.set_num_threads(1)
    asset = Asset(source)
    points = reference_uniform_points(np.random.default_rng(28104 + index), probe_count)
    truth = truth_at(asset, points)
    if int(truth.sum()) != expected:
        raise ValueError(f"reference probe count does not match for {source.stem}")
    center = asset.solid.bounds.mean(axis=0)
    half_span = asset.solid.extents * 0.55
    boxes = {
        "world": (np.full(3, -1.0), np.full(3, 1.0)),
        "object_axes": (center - half_span, center + half_span),
        **predicted_boxes,
    }
    result = {}
    for resolution in resolutions:
        predictions = {}
        offsets = torch.zeros((1, 3, resolution, resolution, resolution))
        for name, (lo, hi) in boxes.items():
            field = reference_lattice(asset, resolution, lo, hi)
            canonical = torch.as_tensor(
                (points * 2 - lo - hi) / (hi - lo), dtype=field.dtype
            )
            covered = canonical.abs().amax(dim=1) <= 1
            if name in ("world", "object_axes") and not bool(covered[truth].all()):
                raise ValueError(
                    f"lattice bounds exclude occupied points for {source.stem}"
                )
            occupied = torch.zeros(len(points), dtype=torch.bool)
            occupied[covered] = torch.cat(
                [
                    sample_deformed_tetrahedra(field, offsets, chunk[None])[0] > 0
                    for chunk in canonical[covered].split(32768)
                ]
            )
            predictions[name] = occupancy_iou(occupied.numpy(), truth)
        result[str(resolution)] = predictions
    return {
        "asset": source.stem,
        "extents": asset.solid.extents.tolist(),
        "oracle_iou": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", nargs="+", required=True)
    parser.add_argument("--predicted-bounds", type=Path)
    parser.add_argument("--resolutions", type=int, nargs="+", default=(16, 32))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if (
        args.output.exists()
        or min(args.resolutions) < 4
        or args.workers < 1
        or audit["split"] != "train"
    ):
        parser.error(
            "use a new report path, resolutions of at least four, and a train audit"
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    base = {
        row["asset"]: row["results"][0]["dense_mesh_occupancy"]["reference"]
        for row in audit["rows"]
    }
    predicted = {}
    if args.predicted_bounds:
        report = json.loads(args.predicted_bounds.read_text())
        if Path(report["audit"]).resolve() != args.audit.resolve():
            parser.error(
                "the predicted boxes must come from the same fixed-photo audit"
            )
        predicted = {row["asset"]: row["predicted_bounds"] for row in report["rows"]}
        if not set(args.assets).issubset(predicted):
            parser.error("the predicted boxes must cover all requested assets")
    jobs = []
    for index, row in enumerate(manifest["assets"]):
        source = sources[row["digest"]]
        if row["split"] == "train" and source.stem in args.assets:
            boxes = {
                f"predicted_axes_{view}_views": np.asarray(data[0]["bounds"])
                for view, data in predicted.get(source.stem, {}).items()
                if view in ("1", "8")
            }
            if any(
                box.shape != (2, 3)
                or not np.isfinite(box).all()
                or (box[0] >= box[1]).any()
                for box in boxes.values()
            ):
                raise ValueError(f"invalid predicted bounds for {source.stem}")
            jobs.append(
                (
                    index,
                    source,
                    args.resolutions,
                    audit["dense_probe_count"],
                    base[source.stem],
                    boxes,
                )
            )
    if {job[1].stem for job in jobs} != set(args.assets):
        parser.error("all requested assets must belong to the scored train split")
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for row in pool.map(score_job, jobs):
            print(json.dumps(row), flush=True)
            rows.append(row)
    write_json(
        args.output,
        {"geometry_uses_truth": True, "audit": str(args.audit), "rows": rows},
    )


if __name__ == "__main__":
    main()
