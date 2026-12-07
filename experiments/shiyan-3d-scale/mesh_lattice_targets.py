"""Exact orthographic occupancy labels on a compact mesh lattice."""

import numpy as np
import torch

from shiyan.three_d.assets import stable_mesh_contains


def column_targets(solid, bounds, shape, *, cap=0.008):
    """Positive inside; magnitude is the capped distance to a Z crossing."""
    x, y, z = [
        np.linspace(lo, hi, size, dtype=np.float64)
        for lo, hi, size in zip(bounds[0], bounds[1], shape, strict=True)
    ]
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    values = np.full((len(xy), len(z)), -cap, dtype=np.float32)
    fallback = []
    for start in range(0, len(xy), 1024):
        columns = xy[start : start + 1024]
        origins = np.column_stack((columns, np.full(len(columns), -2.0)))
        directions = np.zeros_like(origins)
        directions[:, 2] = 1
        hits, ray_ids, _ = solid.ray.intersects_location(
            origins, directions, multiple_hits=True
        )
        order = np.lexsort((hits[:, 2], ray_ids))
        counts = np.bincount(ray_ids, minlength=len(columns))
        offsets = np.r_[0, counts.cumsum()]
        for ray in np.flatnonzero(counts):
            depth = hits[order[offsets[ray] : offsets[ray + 1]], 2]
            if len(depth) % 2:
                fallback.append(start + ray)
                continue
            between = np.searchsorted(depth, z) % 2 == 1
            distance = np.abs(z[:, None] - depth).min(axis=1).clip(max=cap)
            values[start + ray] = np.where(between, distance, -distance)
    if fallback:
        points = np.concatenate(
            [
                np.broadcast_to(xy[fallback, None, :], (len(fallback), len(z), 2)),
                np.broadcast_to(z[None, :, None], (len(fallback), len(z), 1)),
            ],
            axis=-1,
        ).astype(np.float32)
        labels = np.concatenate(
            [
                stable_mesh_contains(solid, chunk)
                for chunk in np.array_split(
                    points.reshape(-1, 3), (points.size // 3 + 4095) // 4096
                )
            ]
        ).reshape(points.shape[:-1])
        values[fallback] = np.where(labels, cap / 4, -cap / 4)
    return values.reshape(shape), len(fallback)


class DenseLatticeTargets:
    """Sample true interior and nearby exterior vertices with equal budgets."""

    def __init__(self, solid, bounds, fields, *, cap=0.008):
        labels, self.odd_columns = column_targets(
            solid, bounds[0].cpu().numpy(), fields.shape[-3:], cap=cap
        )
        self.signed = torch.as_tensor(labels, device=fields.device).flatten()
        inside = self.signed > 0
        adjacent = self.signed.abs() < cap - 1e-6
        self.groups = (
            torch.where(inside)[0],
            torch.where(~inside & (adjacent | (fields.flatten() > -2.5)))[0],
        )
        if any(not group.numel() for group in self.groups):
            raise ValueError(
                "dense lattice must have both interior and nearby exterior"
            )

    def draw(self, generator, count=32768):
        chosen = torch.cat(
            [
                group[
                    torch.randint(
                        len(group), (count,), device=group.device, generator=generator
                    )
                ]
                for group in self.groups
            ]
        )
        return chosen, self.signed[chosen]
