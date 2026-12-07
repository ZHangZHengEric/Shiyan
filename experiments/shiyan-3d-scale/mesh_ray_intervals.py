"""Prepare geometry supervision at every occupied interval of reference rays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest
from torch.nn import functional as F


def axis_crossings(mesh, axis, side, rng, *, paired_profiles=False):
    plane_axes = [dimension for dimension in range(3) if dimension != axis]
    bounds = mesh.bounds[:, plane_axes]
    offsets = (np.arange(side) + 0.5) / side
    plane = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), axis=-1)
    positions = plane.reshape(-1, 2)
    positions += rng.uniform(-0.35 / side, 0.35 / side, size=positions.shape)
    plane = bounds[0] + (bounds[1] - bounds[0]) * positions
    origins = np.zeros((len(plane), 3))
    origins[:, plane_axes] = plane
    origins[:, axis] = -2
    directions = np.zeros_like(origins)
    directions[:, axis] = 1
    points, widths = [], []
    valid_rays = odd_rays = internal_crossings = 0
    for lo in range(0, len(origins), 1024):
        rays = origins[lo : lo + 1024]
        hits, which, _ = mesh.ray.intersects_location(
            rays, directions[lo : lo + len(rays)], multiple_hits=True
        )
        order = np.lexsort((hits[:, axis], which))
        counts = np.bincount(which, minlength=len(rays))
        edges = np.r_[0, counts.cumsum()]
        for ray in np.flatnonzero(counts):
            if counts[ray] % 2:
                odd_rays += 1
                continue
            cuts = hits[order[edges[ray] : edges[ray + 1]], axis]
            entries, exits = cuts[::2], cuts[1::2]
            length = exits - entries
            previous = np.r_[-1.0, exits[:-1]]
            following = np.r_[entries[1:], 1.0]
            gaps = np.stack((entries - previous, following - exits), axis=1)
            sides = np.stack((entries, exits), axis=1)
            gap_step = np.minimum(gaps * 0.25, 0.006)
            sign = np.array([-1.0, 1.0])
            outside = sides + sign * gap_step
            middle = np.broadcast_to(((entries + exits) / 2)[:, None], sides.shape)
            positions = np.stack((sides, middle, outside), axis=-1)
            good = (length[:, None] > 2e-5) & (gap_step > 2e-5)
            if paired_profiles:
                complete = good.all(axis=1)
                if not complete.any():
                    continue
                profile = np.column_stack(
                    (outside[:, 0], entries, middle[:, 0], exits, outside[:, 1])
                )
                points_on_ray = profile[complete]
                interval_widths = length[complete]
            else:
                if not good.any():
                    continue
                points_on_ray = positions[good]
                interval_widths = np.broadcast_to(length[:, None], good.shape)[good]
            ray_samples = np.broadcast_to(rays[ray], (*points_on_ray.shape, 3)).copy()
            ray_samples[..., axis] = points_on_ray
            points.append(ray_samples)
            widths.append(interval_widths)
            valid_rays += 1
            internal_crossings += int(good.sum()) - int(good[0, 0]) - int(good[-1, 1])
    if not points:
        raise ValueError(f"axis {axis} has no unambiguous positive-length intervals")
    return (
        np.concatenate(points),
        np.concatenate(widths),
        (valid_rays, odd_rays, internal_crossings),
    )


def prepare_one(job):
    path, digest, side, samples, paired_profiles = job
    mesh = Asset(path).solid
    rng = np.random.default_rng([7951113, int(digest[:8], 16)])
    selected, counts = [], []
    for axis in range(3):
        points, widths, stats = axis_crossings(
            mesh, axis, side, rng, paired_profiles=paired_profiles
        )
        weights = 0.35 + 0.65 / (1 + widths / 0.02)
        chosen = rng.choice(
            len(points),
            size=samples,
            replace=len(points) < samples,
            p=weights / weights.sum(),
        )
        selected.append(points[chosen].astype(np.float32))
        counts.append(stats)
    return np.stack(selected), np.asarray(counts, dtype=np.int32)


class FullRayBoundaryTargets:
    def __init__(self, path, manifest_path, digests, device, *, paired_profiles=False):
        key = "paired_profiles" if paired_profiles else "triplets"
        point_count = 5 if paired_profiles else 3
        with np.load(path, allow_pickle=False) as data:
            names = data["digests"].tolist()
            triplets = data[key]
            if (
                data["manifest_sha256"].item() != file_digest(manifest_path)
                or set(names) != set(digests)
                or len(set(names)) != len(names)
                or triplets.ndim != 5
                or triplets.shape[:2] != (len(names), 3)
                or triplets.shape[-2:] != (point_count, 3)
                or triplets.shape[2] < 1
                or not np.isfinite(triplets).all()
                or (np.abs(triplets) > 1).any()
            ):
                raise ValueError("ray intervals must match the training split")
        order = {name: i for i, name in enumerate(names)}
        self.points = torch.from_numpy(triplets[[order[name] for name in digests]]).to(
            device
        )
        self.generator = torch.Generator(device=device).manual_seed(911673)

    def draw_boundaries(self, indices, count=126):
        device = self.points.device
        sample = torch.randint(
            self.points.shape[2],
            (len(indices), 3, count // 3),
            device=device,
            generator=self.generator,
        )
        axes = torch.arange(3, device=device)[None, :, None]
        return self.points[indices[:, None, None], axes, sample].flatten(1, 2)


def paired_profile_loss(logits, points, *, balance_sides=False):
    """Compare exact occupied lengths in a linearly interpolated ray profile."""
    left, right = logits[..., :-1], logits[..., 1:]
    positive_left, positive_right = left > 0, right > 0
    magnitude = (left.abs() + right.abs()).clamp_min(1e-6)
    crossing_fraction = (left.clamp_min(0) + right.clamp_min(0)) / magnitude
    fraction = torch.where(
        positive_left != positive_right,
        crossing_fraction,
        positive_left.to(logits.dtype),
    )
    segment_length = points.diff(dim=-2).norm(dim=-1)
    predicted_length = fraction * segment_length
    intersection = predicted_length[..., 1:3].sum(dim=-1)
    true_length = segment_length[..., 1:3].sum(dim=-1)
    if balance_sides:
        interior_miss = 1 - intersection / true_length.clamp_min(1e-6)
        exterior_fill = 0.5 * (fraction[..., 0] + fraction[..., 3])
        overlap_error = 0.5 * (interior_miss + exterior_fill)
    else:
        excess = predicted_length[..., 0] + predicted_length[..., 3]
        overlap_error = 1 - intersection / (true_length + excess).clamp_min(1e-6)
    # Preserve gradients if a complete interval is missing or filled.
    sign_loss = (
        F.softplus(logits[..., 0])
        + F.softplus(-logits[..., 2])
        + F.softplus(logits[..., 4])
    ) / 3
    return (overlap_error + 0.25 * sign_loss).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--samples-per-axis", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--paired-profiles", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.side, args.samples_per_axis, args.workers) < 1:
        parser.error("use a new output and positive sampling settings")
    manifest_path = args.dataset / "manifest.json"
    records = [
        r
        for r in json.loads(manifest_path.read_text())["assets"]
        if r["split"] == "train"
    ]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    digests = [row["digest"] for row in records]
    jobs = [
        (
            sources[digest],
            digest,
            args.side,
            args.samples_per_axis,
            args.paired_profiles,
        )
        for digest in digests
    ]
    if not jobs or len(set(digests)) != len(digests):
        parser.error("training manifest must contain distinct asset digests")
    key = "paired_profiles" if args.paired_profiles else "triplets"
    point_count = 5 if args.paired_profiles else 3
    packed = np.empty(
        (len(jobs), 3, args.samples_per_axis, point_count, 3), dtype=np.float32
    )
    stats = np.empty((len(jobs), 3, 3), dtype=np.int32)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (triplets, count) in enumerate(pool.map(prepare_one, jobs)):
            packed[i] = triplets
            stats[i] = count
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(json.dumps({"labeled": i + 1, "total": len(jobs)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                digests=digests,
                **{key: packed},
                statistics=stats,
                manifest_sha256=file_digest(manifest_path),
            )
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
