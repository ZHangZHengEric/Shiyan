"""Label the two surfaces and empty interval of gaps seen along photo rays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from prepare_photo_ray_intervals import photo_ray_crossings
from shiyan.three_d.assets import Asset, stable_mesh_contains
from shiyan.three_d.data import file_digest


SAMPLES = (
    "near_solid",
    "near_boundary",
    "near_empty",
    "gap_middle",
    "far_empty",
    "far_boundary",
    "far_solid",
)
MIN_SEPARATION = 0.004
SIGNED_SAMPLES = (0, 2, 3, 4, 6)
INSIDE = np.asarray([True, False, False, False, True])


def label_view(mesh, dimensions, camera, image_size, side, budget, rng):
    origin, rays, pixels, offset, crossings, _, _ = photo_ray_crossings(
        mesh, dimensions, camera, image_size, side
    )
    candidates = []
    for ray, bounds in crossings:
        for left, front, back, right in zip(
            bounds[:-2:2], bounds[1:-2:2], bounds[2:-1:2], bounds[3::2], strict=True
        ):
            width = back - front
            if min(front - left, right - back) < MIN_SEPARATION or width < 0.01:
                continue
            inward_near = min((front - left) / 3, 0.008)
            inward_far = min((right - back) / 3, 0.008)
            outside = min(width / 4, 0.008)
            depths = (
                front - inward_near,
                front,
                front + outside,
                (front + back) / 2,
                back - outside,
                back,
                back + inward_far,
            )
            world = origin + rays[ray] * (offset + np.asarray(depths))[:, None]
            if np.abs(world).max() <= 1:
                candidates.append((pixels[ray], world, width))
    points = np.zeros((budget, len(SAMPLES), 3), dtype=np.float16)
    indices = np.full(budget, -1, dtype=np.int16)
    widths = np.zeros(budget, dtype=np.float16)
    if candidates:
        order = rng.permutation(len(candidates))
        seen = set()
        kept = 0
        for start in range(0, len(order), budget):
            batch = [candidates[index] for index in order[start : start + budget]]
            stored = np.asarray([point for _, point, _ in batch], dtype=np.float16)
            signed = stored[:, SIGNED_SAMPLES].reshape(-1, 3)
            inside = stable_mesh_contains(mesh, signed).reshape(-1, len(INSIDE))
            usable = (inside == INSIDE).all(axis=-1)
            for (pixel, _, width), world, valid in zip(
                batch, stored, usable, strict=True
            ):
                if not valid or pixel in seen:
                    continue
                indices[kept], points[kept], widths[kept] = pixel, world, width
                seen.add(pixel)
                kept += 1
                if kept == budget:
                    break
            if kept == budget:
                break
    return points, indices, widths


def prepare(job):
    source, cache, image_size, side, budget, digest = job
    mesh = Asset(source).solid
    with np.load(cache, allow_pickle=False) as rendered:
        views = [
            label_view(
                mesh,
                dims,
                camera,
                image_size,
                side,
                budget,
                np.random.default_rng([18031, int(digest[:8], 16), index]),
            )
            for index, (dims, camera) in enumerate(
                zip(rendered["view_dimensions"], rendered["view_cameras"], strict=True)
            )
        ]
    points, pixels, widths = zip(*views, strict=True)
    return np.stack(points), np.stack(pixels), np.stack(widths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--grid-size", type=int, choices=(16, 32), default=16)
    parser.add_argument("--rays-per-view", type=int, default=32)
    parser.add_argument("--asset", action="append", default=[])
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    side, size, budget = args.grid_size, manifest["image_size"], args.rays_per_view
    if (
        args.output.exists()
        or args.workers < 1
        or size % side
        or not 1 <= budget <= side**2
    ):
        parser.error("use a new output and a positive budget on a matching photo grid")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    rows = [
        row
        for row in manifest["assets"]
        if row["split"] == "train"
        and (not args.asset or sources[row["digest"]].stem in args.asset)
    ]
    if not rows or (args.asset and len(rows) != len(set(args.asset))):
        parser.error("select distinct known training assets")
    shape = (len(rows), manifest["views"], budget)
    points = np.empty((*shape, len(SAMPLES), 3), dtype=np.float16)
    pixels = np.empty(shape, dtype=np.int16)
    widths = np.empty(shape, dtype=np.float16)
    digests = [row["digest"] for row in rows]
    jobs = [
        (sources[digest], args.dataset / row["file"], size, side, budget, digest)
        for row, digest in zip(rows, digests, strict=True)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(prepare, jobs)):
            points[i], pixels[i], widths[i] = result
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                print(
                    json.dumps({"prepared": i + 1, "expected": len(rows)}), flush=True
                )
    valid = pixels >= 0
    if (
        not valid.any()
        or not np.isfinite(points).all()
        or not (widths[valid] > 0).all()
    ):
        raise ValueError("No valid gaps or nonfinite target geometry")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(
                file,
                points=points,
                pixels=pixels,
                widths=widths,
                valid=valid,
                digests=np.asarray(digests),
                sample_names=np.asarray(SAMPLES),
                manifest_sha256=file_digest(manifest_path),
                grid_size=side,
                target_format="photo-ray-gap-brackets-v1",
            )
            file.flush()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "assets": len(rows),
                "assets_with_gaps": int(valid.any(axis=(1, 2)).sum()),
                "gaps": int(valid.sum()),
                "median_gap_width": float(np.median(widths[valid])),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
