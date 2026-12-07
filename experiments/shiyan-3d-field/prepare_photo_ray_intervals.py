"""Generate first hit, last hit and solid thickness aligned to cached RGB photos."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from prepare_surface_maps import view_rays
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


TARGET_FORMAT = "camera-ray-intervals-v1"


def photo_ray_crossings(mesh, dimensions, camera, image_size, side):
    origin, forward, rays, pixels = view_rays(dimensions, camera, image_size, side)
    hits, indices, _ = mesh.ray.intersects_location(
        np.broadcast_to(origin, rays.shape), rays, multiple_hits=True
    )
    target_depth = (camera[3:6] - origin) @ forward
    if not len(indices):
        return origin, rays, pixels, target_depth, (), 0, 0
    depth = (hits - camera[3:6]) @ forward
    order = np.lexsort((depth, indices))
    ray, depth = indices[order], depth[order]
    # Coincident triangle hits describe one crossing of a welded surface.
    distinct = np.r_[True, (ray[1:] != ray[:-1]) | (np.diff(depth) > 1e-7)]
    ray, depth = ray[distinct], depth[distinct]
    indices, first, counts = np.unique(ray, return_index=True, return_counts=True)
    paired = counts % 2 == 0
    crossings = [
        (index, depth[start : start + length])
        for index, start, length in zip(
            indices[paired], first[paired], counts[paired], strict=True
        )
    ]
    return (
        origin,
        rays,
        pixels,
        target_depth,
        crossings,
        int((~paired).sum()),
        len(indices),
    )


def ray_interval_map(mesh, dimensions, camera, image_size, *, side=None):
    side = image_size // 16 if side is None else side
    _, _, pixels, _, crossings, dropped, total = photo_ray_crossings(
        mesh, dimensions, camera, image_size, side
    )
    result = np.zeros((4, side**2), dtype=np.float32)
    for ray, bounds in crossings:
        pixel = pixels[ray]
        result[:, pixel] = (
            bounds[0],
            bounds[-1],
            (bounds[1::2] - bounds[::2]).sum(),
            1.0,
        )
    return result.reshape(4, side, side), dropped, total


def prepare(job):
    path, cached, image_size, side = job
    mesh = Asset(path).solid
    with np.load(cached, allow_pickle=False) as cache:
        results = [
            ray_interval_map(mesh, dimensions, camera, image_size, side=side)
            for dimensions, camera in zip(
                cache["view_dimensions"], cache["view_cameras"], strict=True
            )
        ]
    return (
        np.stack([maps for maps, _, _ in results]),
        sum(dropped for _, dropped, _ in results),
        sum(total for _, _, total in results),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grid-size", type=int, choices=(16, 32, 64))
    parser.add_argument("--asset", action="append", default=[])
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    size = manifest["image_size"]
    side = args.grid_size or size // 16
    if (
        args.workers < 1
        or side < 2
        or (args.grid_size is None and size % 16)
        or size % side
        or args.output.exists()
    ):
        parser.error(
            "use a new output, positive workers, and a grid that divides image size"
        )
    sources = {
        r["digest"]: Path(r["path"])
        for r in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    rows = [
        row
        for row in manifest["assets"]
        if row["split"] == "train"
        and (not args.asset or sources[row["digest"]].stem in args.asset)
    ]
    if not rows or (args.asset and len(rows) != len(set(args.asset))):
        parser.error("select known training assets")
    jobs = [
        (sources[row["digest"]], args.dataset / row["file"], size, side) for row in rows
    ]
    maps = np.empty((len(jobs), manifest["views"], 4, side, side), dtype=np.float16)
    dropped = total = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (asset_maps, invalid, hits) in enumerate(pool.map(prepare, jobs)):
            maps[i] = asset_maps
            dropped += invalid
            total += hits
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(
                    json.dumps({"prepared": i + 1, "expected": len(jobs)}), flush=True
                )
    if not total or dropped / total > 0.05 or not np.isfinite(maps).all():
        raise ValueError(f"unreliable ray crossings: {dropped}/{total} unpaired")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=args.output.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(
            stream,
            maps=maps,
            digests=np.array([row["digest"] for row in rows]),
            manifest_sha256=file_digest(manifest_path),
            target_format=TARGET_FORMAT,
            grid_size=side,
            unpaired_rays=dropped,
            hit_rays=total,
        )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "train_assets": len(jobs),
                "views_per_asset": manifest["views"],
                "grid_size": side,
                "paired_hit_rays": total - dropped,
                "unpaired_hit_rays": dropped,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
