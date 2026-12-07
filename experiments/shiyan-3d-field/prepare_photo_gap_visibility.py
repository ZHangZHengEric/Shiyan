"""Mark which cached photos can see each labeled gap boundary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def visible_points(mesh, points, dimensions, camera, image_size):
    yaw, pitch, radius = camera[:3]
    origin = radius * np.asarray(
        (np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch))
    )
    forward = camera[3:6] - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rays = points - origin
    depth = rays @ forward
    dimensions = np.asarray(dimensions, dtype=float)
    width, height = np.rint(dimensions * image_size / max(dimensions)).clip(1)
    horizontal, vertical = rays @ right, rays @ up
    pixel_pitch = 0.9 / min(width, height)
    inside = (
        (depth > 0)
        & (np.abs(horizontal) <= 0.5 * width * pixel_pitch * depth)
        & (np.abs(vertical) <= 0.5 * height * pixel_pitch * depth)
    )
    valid = np.flatnonzero(inside)
    if not len(valid):
        return inside
    camera_rays = rays[valid]
    locations, indices, _ = mesh.ray.intersects_location(
        np.broadcast_to(origin, camera_rays.shape), camera_rays, multiple_hits=False
    )
    observed = np.zeros(len(points), dtype=bool)
    hits = valid[indices]
    observed[hits] = np.linalg.norm(locations - points[hits], axis=-1) <= 0.002
    return observed


def prepare(job):
    source, cache, size, points, valid = job
    support = np.zeros((*valid.shape, 2), dtype=np.uint64)
    if not valid.any():
        return support
    boundaries = points[valid][:, (1, 5)].reshape(-1, 3).astype(np.float32)
    mesh = Asset(source).solid
    visibility = np.zeros(len(boundaries), dtype=np.uint64)
    with np.load(cache, allow_pickle=False) as prepared:
        for index, (dim, camera) in enumerate(
            zip(prepared["view_dimensions"], prepared["view_cameras"], strict=True)
        ):
            seen = visible_points(mesh, boundaries, dim, camera, size)
            visibility[seen] |= np.uint64(1) << np.uint64(index)
    support[valid] = visibility.reshape(-1, 2)
    return support


def prefix_statistics(support, valid, fixed_pool):
    result = {
        view: {"gaps": 0, "either_endpoint": 0, "both_endpoints": 0}
        for view in (1, 2, 8)
    }
    for index, mask in enumerate(support):
        order = np.random.default_rng([42, 0, index]).choice(
            fixed_pool, size=8, replace=False
        )
        for view, result_row in result.items():
            bits = sum(1 << int(i) for i in order[:view])
            seen = (mask[order[:view]] & np.uint64(bits)) != 0
            eligible = valid[index, order[:view]]
            result_row["gaps"] += int(eligible.sum())
            result_row["either_endpoint"] += int((eligible & seen.any(-1)).sum())
            result_row["both_endpoints"] += int((eligible & seen.all(-1)).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "gaps", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    view_count = manifest["views"]
    fixed_pool = manifest.get("fixed_training_view_pool", view_count)
    if (
        args.output.exists()
        or args.workers < 1
        or not 8 <= fixed_pool <= view_count <= 64
    ):
        parser.error("use a new output with a supported explicit view roster")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [row for row in manifest["assets"] if row["split"] == "train"]
    digests = [row["digest"] for row in train]
    with np.load(args.gaps, allow_pickle=False) as archive:
        if (
            archive["target_format"].item() != "photo-ray-gap-brackets-v1"
            or archive["digests"].tolist() != digests
            or archive["manifest_sha256"].item() != file_digest(manifest_path)
        ):
            raise ValueError("Expected complete ray gaps in dataset training order")
        points, valid = archive["points"], archive["valid"]
    if points.shape[:3] != valid.shape or valid.shape[:2] != (len(train), view_count):
        raise ValueError("Gap target shape does not match the photo roster")
    support = np.empty((*valid.shape, 2), dtype=np.uint64)
    jobs = (
        (
            sources[row["digest"]],
            args.dataset / row["file"],
            manifest["image_size"],
            points[index],
            valid[index],
        )
        for index, row in enumerate(train)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, labels in enumerate(pool.map(prepare, jobs, chunksize=2)):
            support[index] = labels
            if (index + 1) % 25 == 0 or index + 1 == len(train):
                print(
                    json.dumps({"assets": index + 1, "expected": len(train)}),
                    flush=True,
                )
    if (support[~valid] != 0).any():
        raise ValueError("Visibility on padded rays is not valid")
    summary = prefix_statistics(support, valid, fixed_pool)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(
                file,
                support=support,
                digests=np.asarray(digests),
                target_format="photo-ray-gap-visibility-v1",
                gap_targets_sha256=file_digest(args.gaps),
                summary_json=json.dumps(summary),
            )
            file.flush()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"assets": len(train), "fixed_prefix": summary}), flush=True)


if __name__ == "__main__":
    main()
