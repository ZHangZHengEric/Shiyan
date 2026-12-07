"""Sample unlit material colors aligned to the input photo's color patches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import trimesh

from prepare_surface_maps import visible_hits
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import file_digest


def labels(asset, dimensions, camera, image_size, grid, samples_per_axis=4):
    side = grid * samples_per_axis
    hits, indices, faces = visible_hits(asset, dimensions, camera, image_size, side)
    buffer = np.zeros((side * side, 4), dtype=np.float32)
    if len(hits):
        barycentric = trimesh.triangles.points_to_barycentric(
            asset.mesh.triangles[faces], hits
        )
        material = asset.materials_at(faces, barycentric)
        opaque = material[:, 5] * (1 - 0.75 * material[:, 6]) >= 0.95
        buffer[indices[opaque], :3] = linear_to_srgb(material[opaque, :3])
        buffer[indices[opaque], 3] = 1
    patches = buffer.reshape(grid, samples_per_axis, grid, samples_per_axis, 4).mean(
        axis=(1, 3)
    )
    patches[..., :3] /= np.maximum(patches[..., 3:], 1e-6)
    return patches.reshape(grid * grid, 4).astype(np.float16)


def label_asset(job):
    path, prepared, size, grid, samples_per_axis = job
    asset = Asset(path)
    with np.load(prepared, allow_pickle=False) as data:
        return np.stack(
            [
                labels(asset, dimensions, camera, size, grid, samples_per_axis)
                for dimensions, camera in zip(
                    data["view_dimensions"], data["view_cameras"], strict=True
                )
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-grid", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--samples-per-axis", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.samples_per_axis) < 1 or args.output.exists():
        parser.error("use a new output path and positive worker and sample counts")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["assets"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs = [
        (
            sources[row["digest"]],
            args.dataset / row["file"],
            manifest["image_size"],
            args.patch_grid,
            args.samples_per_axis,
        )
        for row in rows
    ]
    values = np.empty(
        (len(rows), manifest["views"], args.patch_grid**2, 4), dtype=np.float16
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, patches in enumerate(pool.map(label_asset, jobs), start=1):
            values[index - 1] = patches
            if index % 50 == 0 or index == len(rows):
                print(json.dumps({"prepared": index, "total": len(rows)}), flush=True)
    temporary = args.output.with_suffix(".partial")
    with temporary.open("xb") as output:
        np.savez_compressed(
            output,
            albedo=values,
            patch_grid=args.patch_grid,
            samples_per_axis=args.samples_per_axis,
            digests=np.array([row["digest"] for row in rows]),
            manifest_sha256=file_digest(manifest_path),
        )
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
