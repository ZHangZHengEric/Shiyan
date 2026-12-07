"""Raycast visible canonical XYZ targets at the image encoder's spatial scale."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from diagnose_silhouettes import camera_basis
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def view_rays(dimensions, camera, image_size, side):
    width, height = [
        max(1, round(int(length) * image_size / max(dimensions)))
        for length in dimensions
    ]
    coordinate = (np.arange(side) + 0.5) * image_size / side
    local_x = coordinate - (image_size - width) // 2
    local_y = coordinate - (image_size - height) // 2
    x, y = np.meshgrid(local_x, local_y)
    valid = np.flatnonzero((x >= 0) & (x < width) & (y >= 0) & (y < height))
    origin, forward, right, up = camera_basis(camera)
    pitch = 0.9 / min(width, height)
    rays = (
        forward
        + (x.ravel()[valid, None] - width / 2) * pitch * right
        + (height / 2 - y.ravel()[valid, None]) * pitch * up
    )
    return origin, forward, rays, valid


def visible_hits(asset, dimensions, camera, image_size, side):
    origin, _, rays, valid = view_rays(dimensions, camera, image_size, side)
    hits, indices, faces = asset.mesh.ray.intersects_location(
        np.broadcast_to(origin, rays.shape), rays, multiple_hits=False
    )
    return hits, valid[indices], faces


def surface_map(asset, dimensions, camera, image_size):
    side = image_size // 16
    hits, indices, _ = visible_hits(asset, dimensions, camera, image_size, side)
    output = np.zeros((side * side, 4), dtype=np.float16)
    output[indices, :3] = hits
    output[indices, 3] = 1
    return output.reshape(side, side, 4).transpose(2, 0, 1)


def label_asset(job):
    source, prepared, size = job
    asset = Asset(source)
    with np.load(prepared, allow_pickle=False) as cache:
        return np.stack(
            [
                surface_map(asset, dimensions, camera, size)
                for dimensions, camera in zip(
                    cache["view_dimensions"], cache["view_cameras"], strict=True
                )
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    size = manifest["image_size"]
    if size % 16 or args.workers < 1 or args.output.exists():
        parser.error("use a new output, positive workers and images divisible by 16")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    jobs = [(sources[row["digest"]], args.dataset / row["file"], size) for row in rows]
    targets = np.empty(
        (len(rows), manifest["views"], 4, size // 16, size // 16), dtype=np.float16
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, maps in enumerate(pool.map(label_asset, jobs)):
            targets[index] = maps
            if (index + 1) % 50 == 0 or index + 1 == len(rows):
                print(
                    json.dumps({"prepared": index + 1, "total": len(rows)}), flush=True
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            maps=targets,
            digests=np.array([row["digest"] for row in rows]),
            manifest_sha256=file_digest(manifest_path),
        )


if __name__ == "__main__":
    main()
