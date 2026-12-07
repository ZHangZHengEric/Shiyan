"""Measure geometry recoverable from cached images with their known render cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from shiyan.three_d.assets import Asset


def silhouette(pixels, original):
    size = pixels.shape[0]
    width, height = [
        max(1, round(length * size / max(original))) for length in original
    ]
    left, top = (size - width) // 2, (size - height) // 2
    content = pixels[top : top + height, left : left + width]
    border = np.concatenate((content[0], content[-1], content[:, 0], content[:, -1]))
    colors, count = np.unique(border, axis=0, return_counts=True)
    background = colors[count.argmax()].astype(np.int16)
    mask = np.abs(content.astype(np.int16) - background).max(axis=2) > 5
    mask = binary_dilation(mask)
    return mask


def camera_basis(camera):
    yaw, elevation, distance, *target = camera
    position = distance * np.array(
        [
            np.cos(yaw) * np.cos(elevation),
            np.sin(elevation),
            np.sin(yaw) * np.cos(elevation),
        ]
    )
    forward = np.asarray(target) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, forward, right, up


def project(points, mask, original, camera):
    position, forward, right, up = camera_basis(camera)
    rays = points - position
    depth = rays @ forward
    viewport_w, viewport_h = original
    height, width = mask.shape
    pitch = 0.9 / min(viewport_w, viewport_h)
    normalized_x = ((rays @ right) / (depth * pitch) + viewport_w / 2) / viewport_w
    normalized_y = (viewport_h / 2 - (rays @ up) / (depth * pitch)) / viewport_h
    x = np.floor(normalized_x * width).astype(int)
    y = np.floor(normalized_y * height).astype(int)
    in_frame = (depth > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    in_mask = np.ones(len(points), dtype=bool)
    in_mask[in_frame] = mask[y[in_frame], x[in_frame]]
    return in_mask, in_frame


def visual_hull(points, views):
    candidates = np.ones(len(points), dtype=bool)
    visibility = np.zeros(len(points), dtype=np.int32)
    for mask, size, camera in views:
        allowed, visible = project(points, mask, size, camera)
        candidates &= allowed
        visibility += visible
    return candidates & (visibility >= 2)


def export_hull(views, path):
    from skimage.measure import marching_cubes
    import trimesh

    resolution = 96
    axis = np.linspace(-1, 1, resolution, dtype=np.float32)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    hull = visual_hull(points.reshape(-1, 3), views).reshape((resolution,) * 3)
    hull &= np.abs(points).max(axis=-1) < 0.80
    vertices, faces, _, _ = marching_cubes(
        0.5 - hull, level=0, spacing=(2 / (resolution - 1),) * 3
    )
    mesh = trimesh.Trimesh(vertices - 1, faces, process=False)
    mesh.export(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh-assets", nargs="*", default=[])
    args = parser.parse_args()
    dataset = args.dataset
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    probes = np.random.default_rng(1729).uniform(-1, 1, (65536, 3)).astype(np.float32)
    pool = np.random.default_rng(955).permutation(manifest["views"])
    view_sets = {
        4: np.random.default_rng(955).choice(manifest["views"], 4, replace=False)
    }
    if manifest["views"] >= 8:
        first = view_sets[4]
        view_sets[8] = np.concatenate((first, pool[~np.isin(pool, first)][:4]))
    outputs = []
    for row in manifest["assets"]:
        if row["split"] != "val":
            continue
        source = sources[row["digest"]]
        ground_truth = Asset(source).contains(probes)
        with np.load(dataset / row["file"], allow_pickle=False) as cache:
            images = cache["images"]
            cameras = cache["view_cameras"]
            sizes = (
                cache["view_dimensions"]
                if "view_dimensions" in cache
                else np.repeat(cache["view_sizes"][:, None], 2, axis=1)
            )
        views = []
        for count, selected in view_sets.items():
            observations = [
                (silhouette(images[index], sizes[index]), sizes[index], cameras[index])
                for index in selected
            ]
            hull = visual_hull(probes, observations)
            overlap = np.count_nonzero(hull & ground_truth)
            views.append(
                {
                    "views": count,
                    "iou": overlap / max(1, np.count_nonzero(hull | ground_truth)),
                    "recall": overlap / max(1, np.count_nonzero(ground_truth)),
                }
            )
            if source.stem in args.mesh_assets and count == max(view_sets):
                export_hull(
                    observations, args.output.with_name(f"{source.stem}-hull.glb")
                )
        outputs.append({"asset": source.stem, "visual_hull": views})
    payload = json.dumps(outputs, indent=2)
    args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
