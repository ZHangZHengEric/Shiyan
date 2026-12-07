"""Render nearest-surface depth for each cached conditioning view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from diagnose_silhouettes import camera_basis
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def depth_view(asset, dimensions, camera, size):
    width, height = np.rint(size * dimensions / max(dimensions)).astype(int)
    origin, forward, right, up = camera_basis(camera)
    pitch = 0.9 / min(width, height)
    x, y = np.meshgrid(
        (np.arange(width) + 0.5 - width / 2) * pitch,
        (height / 2 - np.arange(height) - 0.5) * pitch,
    )
    directions = forward + x.reshape(-1, 1) * right + y.reshape(-1, 1) * up
    depth = np.zeros(len(directions), dtype=np.float16)
    for start in range(0, len(directions), 1024):
        rays = directions[start : start + 1024]
        hits, indices, _ = asset.mesh.ray.intersects_location(
            np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
        )
        depth[start + indices] = (hits - origin) @ forward
    canvas = np.zeros((size, size), dtype=np.float16)
    top, left = (size - height) // 2, (size - width) // 2
    canvas[top : top + height, left : left + width] = depth.reshape(height, width)
    return canvas


def label_asset(job):
    source, cache_path, size = job
    asset = Asset(source)
    with np.load(cache_path, allow_pickle=False) as cache:
        dimensions = (
            cache["view_dimensions"]
            if "view_dimensions" in cache
            else np.repeat(cache["view_sizes"][:, None], 2, axis=1)
        )
        return np.stack(
            [
                depth_view(asset, dim, pose, size)
                for dim, pose in zip(dimensions, cache["view_cameras"])
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["assets"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    jobs = [
        (sources[row["digest"]], args.dataset / row["file"], manifest["image_size"] // 4)
        for row in rows
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        depths = list(executor.map(label_asset, jobs))
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            depths=np.stack(depths),
            digests=np.array([row["digest"] for row in rows]),
            manifest_sha256=file_digest(manifest_path),
        )
    print(f"Prepared depth supervision for {len(rows)} assets", flush=True)


if __name__ == "__main__":
    main()
