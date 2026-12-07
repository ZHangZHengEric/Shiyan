"""Measure whether feature matches from rendered RGB support accurate triangulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import SIFT, match_descriptors

from diagnose_photo_color import pose
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import render_views, write_json


def feature_points(image, dimensions):
    size = len(image)
    width, height = [
        max(1, round(int(value) * size / max(dimensions))) for value in dimensions
    ]
    left, top = (size - width) // 2, (size - height) // 2
    crop = image[top : top + height, left : left + width]
    sift = SIFT(upsampling=1, n_octaves=4)
    try:
        sift.detect_and_extract(rgb2gray(crop))
    except RuntimeError:
        return np.empty((0, 2)), np.empty((0, 128), dtype=np.uint8)
    coords = sift.positions
    indices = np.clip(np.rint(coords).astype(int), (0, 0), (height - 1, width - 1))
    rgb = crop[indices[:, 0], indices[:, 1]]
    boundary = crop[0, 0].astype(float)
    valid = (
        (np.abs(rgb.astype(float) - boundary).max(axis=1) >= 8)
        & (coords[:, 0] >= 2)
        & (coords[:, 0] < height - 2)
        & (coords[:, 1] >= 2)
        & (coords[:, 1] < width - 2)
    )
    center = np.array((height, width)) * 0.5
    rays = (coords[valid] + 0.5 - center) * (0.9 / min(width, height))
    return rays, sift.descriptors[valid]


def camera_rays(pixel_rays, camera):
    origin, forward, right, up = pose(camera)
    rays = forward + pixel_rays[:, 1:2] * right - pixel_rays[:, 0:1] * up
    return origin, rays / np.linalg.norm(rays, axis=1, keepdims=True)


def triangulate(origin1, ray1, origin2, ray2):
    offset = origin2 - origin1
    coupling = np.einsum("ij,ij->i", ray1, ray2)
    determinant = 1 - coupling**2
    projected1, projected2 = ray1 @ offset, ray2 @ offset
    safe = np.maximum(determinant, 1e-6)
    first = (projected1 - coupling * projected2) / safe
    second = (coupling * projected1 - projected2) / safe
    p1 = origin1 + first[:, None] * ray1
    p2 = origin2 + second[:, None] * ray2
    midpoint = (p1 + p2) * 0.5
    valid = (
        (first > 0)
        & (second > 0)
        & (determinant >= 0.025)
        & (np.linalg.norm(p1 - p2, axis=1) <= 0.035)
        & (np.abs(midpoint).max(axis=1) <= 0.85)
    )
    return midpoint[valid]


def evaluate_asset(job):
    row, path, settings = job
    asset = Asset(path)
    images, _, dimensions, cameras = render_views(
        asset, np.random.default_rng([38624, int(row["digest"][:8], 16)]), *settings
    )
    features = [
        feature_points(image, shape)
        for image, shape in zip(images, dimensions, strict=True)
    ]
    result = {"asset": path.stem, "keypoints": [len(points) for points, _ in features]}
    for span in (1, 2):
        proposed = 0
        triangulated = []
        for i in range(len(images)):
            j = (i + span) % len(images)
            p, a = features[i]
            q, b = features[j]
            if len(p) < 2 or len(q) < 2:
                continue
            match = match_descriptors(a, b, cross_check=True, max_ratio=0.76)
            proposed += len(match)
            if len(match):
                origins_and_rays = (
                    *camera_rays(p[match[:, 0]], cameras[i]),
                    *camera_rays(q[match[:, 1]], cameras[j]),
                )
                triangulated.append(triangulate(*origins_and_rays))
        points = np.concatenate(triangulated) if triangulated else np.empty((0, 3))
        distances = []
        for start in range(0, len(points), 256):
            _, distance, _ = asset.solid.nearest.on_surface(points[start : start + 256])
            distances.extend(distance.tolist())
        result[f"span_{span}"] = {
            "matches": proposed,
            "triangulated": len(points),
            "near_surface": sum(d <= 0.03 for d in distances),
            "median_distance": float(np.median(distances)) if distances else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (row, sources[row["digest"]], settings)
        for row in manifest["assets"]
        if row["split"] == "val"
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(evaluate_asset, jobs), start=1):
            rows.append(result)
            if index % 10 == 0:
                print(json.dumps({"scored": index, "total": len(jobs)}), flush=True)
    summary = {}
    for span in (1, 2):
        values = [r[f"span_{span}"] for r in rows]
        summary[span] = {
            "mean_matches": mean(r["matches"] for r in values),
            "mean_triangulated": mean(r["triangulated"] for r in values),
            "mean_near_surface": mean(r["near_surface"] for r in values),
            "assets_with_at_least_20_surface_points": sum(
                r["near_surface"] >= 20 for r in values
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "known_render_cameras": True,
            "assets": len(rows),
            "summary": summary,
            "rows": rows,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
