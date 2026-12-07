"""Record a surface position and its unlit base color from the same camera ray."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import trimesh

from prepare_surface_maps import visible_hits
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import file_digest


def visible_material_targets(asset, dimensions, pose, image_size, side):
    xyz, indices, faces = visible_hits(asset, dimensions, pose, image_size, side)
    points = np.zeros((side**2, 4), dtype=np.float16)
    base_color = np.zeros_like(points)
    if len(indices):
        weights = trimesh.triangles.points_to_barycentric(
            asset.mesh.triangles[faces], xyz
        )
        material = asset.materials_at(faces, weights)
        opaque = material[:, 5] * (1 - 0.75 * material[:, 6]) >= 0.95
        points[indices, :3] = xyz
        points[indices, 3] = 1
        base_color[indices[opaque], :3] = linear_to_srgb(material[opaque, :3])
        base_color[indices[opaque], 3] = 1
    return points.reshape(side, side, 4).transpose(2, 0, 1), base_color


def label(job):
    source, asset_cache, image_size, side, selected_views = job
    asset = Asset(source)
    with np.load(asset_cache, allow_pickle=False) as cache:
        dimensions = cache["view_dimensions"][selected_views]
        poses = cache["view_cameras"][selected_views]
    return tuple(
        np.stack(values)
        for values in zip(
            *(
                visible_material_targets(asset, size, pose, image_size, side)
                for size, pose in zip(dimensions, poses, strict=True)
            ),
            strict=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patch-grid", type=int)
    parser.add_argument("--views-per-asset", type=int)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--train-only", action="store_true")
    split.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    path = args.dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    image_size = manifest["image_size"]
    if image_size % 16 or args.workers < 1 or args.output.exists():
        parser.error("use images divisible by 16, positive workers and a new archive")
    side = args.patch_grid if args.patch_grid is not None else image_size // 16
    view_count = (
        args.views_per_asset if args.views_per_asset is not None else manifest["views"]
    )
    if not 2 <= side <= image_size or not 1 <= view_count <= manifest["views"]:
        parser.error(
            "the patch grid and number of selected views must match the cached images"
        )
    sources = {
        entry["digest"]: Path(entry["path"])
        for entry in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    selected_split = "train" if args.train_only else "val" if args.val_only else None
    rows = [
        row
        for row in manifest["assets"]
        if selected_split is None or row["split"] == selected_split
    ]
    if not rows:
        parser.error("the selected split contains no assets")
    view_indices = np.stack(
        [
            np.arange(view_count)
            if view_count == manifest["views"]
            else np.sort(
                np.random.default_rng([36820, int(row["digest"][:8], 16)]).choice(
                    manifest["views"], view_count, replace=False
                )
            )
            for row in rows
        ]
    )
    jobs = [
        (sources[row["digest"]], args.dataset / row["file"], image_size, side, indices)
        for row, indices in zip(rows, view_indices, strict=True)
    ]
    maps = np.empty((len(rows), view_count, 4, side, side), dtype=np.float16)
    albedo = np.empty((len(rows), view_count, side**2, 4), dtype=np.float16)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (sample_maps, sample_colors) in enumerate(pool.map(label, jobs)):
            maps[index] = sample_maps
            albedo[index] = sample_colors
            if (index + 1) % 100 == 0 or index + 1 == len(rows):
                print(
                    json.dumps({"prepared": index + 1, "total": len(rows)}), flush=True
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("xb") as stream:
        np.savez_compressed(
            stream,
            maps=maps,
            albedo=albedo,
            digests=np.asarray([row["digest"] for row in rows]),
            patch_grid=side,
            view_indices=view_indices,
            train_only=args.train_only,
            split=selected_split or "all",
            paired_visible_rays=True,
            manifest_sha256=file_digest(path),
        )
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
