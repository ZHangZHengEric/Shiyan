"""Supervise projected support and thickness on the lattice that emits the mesh."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def ray_grid(side):
    coordinates = (np.arange(side) + 0.5) * (2 / side) - 1
    plane = np.stack(np.meshgrid(coordinates, coordinates, indexing="ij"), axis=-1)
    origins = np.zeros((3, side**2, 3), dtype=np.float32)
    for axis in range(3):
        origins[axis][:, [dim for dim in range(3) if dim != axis]] = plane.reshape(
            -1, 2
        )
    return origins


def measure_rays(source, origins):
    mesh = Asset(source).solid
    thickness = np.zeros(origins.shape[:2], dtype=np.float32)
    interior_depth = np.zeros((*thickness.shape, 2), dtype=np.float32)
    interior_width = np.zeros_like(interior_depth)
    for axis, points in enumerate(origins):
        start = points.copy()
        start[:, axis] = -1
        direction = np.zeros_like(points)
        direction[:, axis] = 1
        hits, which, _ = mesh.ray.intersects_location(
            start, direction, multiple_hits=True
        )
        counts = np.bincount(which, minlength=len(points))
        ordered = np.lexsort((hits[:, axis], which))
        offsets = np.r_[0, counts.cumsum()]
        for ray in np.flatnonzero(counts):
            if counts[ray] % 2:
                thickness[axis, ray] = -1
                continue
            crossings = hits[ordered[offsets[ray] : offsets[ray + 1]], axis]
            widths = crossings[1::2] - crossings[::2]
            centers = (crossings[1::2] + crossings[::2]) / 2
            thickness[axis, ray] = widths.sum()
            interior_depth[axis, ray] = centers[[0, -1]]
            interior_width[axis, ray] = widths[[0, -1]]
    return thickness, interior_depth, interior_width


class OrthographicTargets:
    def __init__(
        self, path, manifest, digests, device, *, include_interiors=False, bracket=False
    ):
        with np.load(path, allow_pickle=False) as cache:
            origins, thickness = cache["origins"], cache["thickness"]
            names = cache["digests"].tolist()
            if (
                cache["manifest_sha256"].item() != file_digest(manifest)
                or len(set(names)) != len(names)
                or set(names) != set(digests)
                or origins.ndim != 3
                or origins.shape[0] != 3
                or origins.shape[-1] != 3
                or thickness.shape != (len(names), *origins.shape[:2])
                or not np.isfinite(origins).all()
                or not np.isfinite(thickness).all()
                or not np.all((thickness == -1) | ((thickness >= 0) & (thickness <= 2)))
            ):
                raise ValueError("orthographic targets must match the training split")
            interiors = (
                (cache["interior_depth"], cache["interior_width"])
                if include_interiors
                else None
            )
            if interiors is not None:
                depth, width = interiors
                if (
                    depth.shape != (*thickness.shape, 2)
                    or width.shape != depth.shape
                    or not np.isfinite(depth).all()
                    or not np.isfinite(width).all()
                    or (np.abs(depth) > 1).any()
                    or (width < 0).any()
                    or (width > np.maximum(thickness, 0)[..., None]).any()
                ):
                    raise ValueError("invalid exact ray interiors")
        positions = {name: index for index, name in enumerate(names)}
        order = [positions[name] for name in digests]
        self.origins = torch.as_tensor(origins.reshape(-1, 3), device=device)
        self.axes = torch.eye(3, device=device).repeat_interleave(
            origins.shape[1], dim=0
        )
        self.thickness = torch.as_tensor(
            thickness.reshape(len(names), -1)[order],
            device=device,
        )
        self.interiors = (
            tuple(
                torch.as_tensor(values.reshape(len(names), -1, 2)[order], device=device)
                for values in interiors
            )
            if interiors is not None
            else None
        )
        self.generator = torch.Generator(device=device).manual_seed(94623)
        self.bracket = bracket
        if not (
            (self.thickness > 0).any(dim=1) & (self.thickness == 0).any(dim=1)
        ).all():
            raise ValueError(
                "orthographic targets require foreground and background rays"
            )

    def draw(self, indices, count=64, steps=256):
        targets = self.thickness[indices]
        chosen = torch.cat(
            [
                torch.multinomial(
                    mask.float(), count // 2, replacement=True, generator=self.generator
                )
                for mask in (targets > 0, targets == 0)
            ],
            dim=1,
        )
        depth = (torch.arange(steps, device=targets.device) + 0.5) * (2 / steps) - 1
        points = self.origins[chosen].unsqueeze(-2)
        points = points + self.axes[chosen].unsqueeze(-2) * depth[:, None]
        interior = None
        if self.interiors is not None:
            hits = chosen[:, : count // 2]
            depths, widths = (
                values[indices[:, None], hits] for values in self.interiors
            )
            origins = self.origins[hits].unsqueeze(-2)
            axes = self.axes[hits].unsqueeze(-2)
            inside = origins + axes * depths.unsqueeze(-1)
            thin = (widths > 0) & (widths < 2 / steps)
            outside = None
            if self.bracket:
                # Before the first entry and after the final exit, the ray
                # is empty even if the mesh has several disjoint intervals.
                outward = depths.new_tensor([-1.0, 1.0])
                outside_depths = (depths + outward * widths).clamp(-1, 1)
                outside = origins + axes * outside_depths.unsqueeze(-1)
            interior = inside, thin, outside
        return points, targets.gather(1, chosen), interior

    def draw_boundaries(self, indices, count=128, *, axis=None):
        """Sample a true crossing, a filled midpoint and certified exterior."""
        depths, widths = (values[indices] for values in self.interiors)
        weights = (widths > 0) / (1 + widths / 0.01)
        if axis is not None:
            weights = weights * self.axes[:, axis][None, :, None]
        weights = weights.flatten(1)
        chosen = torch.multinomial(
            weights, count, replacement=True, generator=self.generator
        )
        ray = chosen // 2
        middle = depths.flatten(1).gather(1, chosen)
        half_width = widths.flatten(1).gather(1, chosen) * 0.5
        outward = (chosen % 2) * 2 - 1
        boundary = middle + outward * half_width
        outside = (boundary + outward * half_width.clamp_max(0.005)).clamp(-1, 1)
        projected = torch.stack((boundary, middle, outside), dim=-1)
        return self.origins[ray, None] + self.axes[ray, None] * projected[..., None]


def orthographic_thickness_loss(logits, target):
    foreground = target > 0
    silhouette = F.binary_cross_entropy_with_logits(
        logits.amax(dim=-1), foreground.float()
    )
    probability = logits.sigmoid()
    occupied = (logits > 0).to(logits.dtype) + (probability - probability.detach())
    expected = target * (logits.shape[-1] / 2)
    thickness = F.smooth_l1_loss(
        occupied.sum(dim=-1).log1p(), expected.log1p(), beta=0.25
    )
    return silhouette + 0.4 * thickness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--side", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    if args.output.exists() or args.side < 2 or args.workers < 1:
        parser.error(
            "use a new output, at least two rays per axis and a positive worker count"
        )
    manifest = args.dataset / "manifest.json"
    names = [
        row["digest"]
        for row in json.loads(manifest.read_text())["assets"]
        if row["split"] == "train"
    ]
    source = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    origins = ray_grid(args.side)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(measure_rays, (source[name] for name in names), repeat(origins))
        )
        thickness, depth, width = (
            np.stack(field) for field in zip(*results, strict=True)
        )
    if not np.all((thickness > 0).any(axis=(1, 2)) & (thickness == 0).any(axis=(1, 2))):
        raise ValueError("every asset needs foreground and background rays")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez_compressed(
            file,
            digests=np.array(names),
            origins=origins,
            thickness=thickness,
            interior_depth=depth,
            interior_width=width,
            manifest_sha256=file_digest(manifest),
        )
    print(
        json.dumps(
            {
                "assets": len(names),
                "rays_per_asset": origins.shape[0] * origins.shape[1],
                "odd_crossing_share": float((thickness < 0).mean()),
            }
        )
    )


if __name__ == "__main__":
    main()
