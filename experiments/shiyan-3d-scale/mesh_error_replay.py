"""Supervise training probes whose occupancy was wrong in a mesh checkpoint."""

import numpy as np
import torch
from torch.nn import functional as F

from shiyan.three_d.data import file_digest
from shiyan.three_d.train import balanced_side_mean


class MeshErrorReplay:
    def __init__(self, path, manifest, checkpoint, records, device):
        with np.load(path, allow_pickle=False) as archive:
            points, sizes = archive["points"], archive["sizes"]
            distances = archive["distances"] if "distances" in archive else None
            keys = archive["digests"].tolist()
            expected = [row["digest"] for row, _ in records]
            if (
                archive["manifest_sha256"].item() != file_digest(manifest)
                or archive["checkpoint_sha256"].item() != file_digest(checkpoint)
                or len(set(keys)) != len(keys)
                or set(keys) != set(expected)
                or points.ndim != 5
                or points.shape[:3] != (len(keys), 8, 2)
                or points.shape[-1] != 3
                or sizes.shape != points.shape[:3]
                or not np.issubdtype(sizes.dtype, np.integer)
                or sizes.min() < 0
                or sizes.max() > points.shape[3]
                or not sizes.any()
                or not np.isfinite(points).all()
                or (np.abs(points) > 1).any()
            ):
                raise ValueError(
                    "mesh error replay must match the training split and starting checkpoint"
                )
            if distances is not None and (
                distances.shape != points.shape[:-1]
                or not np.isfinite(distances).all()
                or (distances < 0).any()
            ):
                raise ValueError(
                    "mesh replay distances must match the probe coordinates"
                )
        lookup = {key: index for index, key in enumerate(keys)}
        order = [lookup[key] for key in expected]
        self.points = torch.as_tensor(points[order], dtype=torch.float32, device=device)
        self.distances = (
            torch.as_tensor(distances[order], dtype=torch.float32, device=device)
            if distances is not None
            else None
        )
        self.valid = (
            torch.arange(points.shape[3], device=device)
            < torch.as_tensor(sizes[order], device=device)[..., None]
        )

    def draw(self, indices, counts):
        return self.points[indices, counts - 1], self.valid[indices, counts - 1]


def replay_sign_loss(logits, valid, outside_weights=None):
    """Adjust snapshot errors still on the wrong side of the isosurface."""
    inside, outside = valid.unbind(dim=1)
    n = inside.shape[1]
    positive, negative = logits[:, :n], logits[:, n:]
    missing = inside & (positive.detach() <= 0)
    excess = outside & (negative.detach() > 0)
    error = F.softplus(torch.cat((-positive, negative), dim=1))
    empty = torch.zeros_like(inside)
    if outside_weights is not None:
        excess = excess * outside_weights
    return balanced_side_mean(
        error, torch.cat((missing, empty), dim=1), torch.cat((empty, excess), dim=1)
    ).mean()


def replay_distance_margin_loss(logits, slopes, valid, distances, limit):
    """Preserve a physical margin at true inside and outside training probes."""
    inside, outside = valid.unbind(dim=1)
    n = inside.shape[1]
    aligned = torch.cat((logits[:, :n], -logits[:, n:]), dim=1)
    margin = distances.flatten(1).clamp_max(limit) * slopes.detach().clamp_min(25)
    error = (margin - aligned).clamp_min(0)
    empty = torch.zeros_like(inside)
    return balanced_side_mean(
        error, torch.cat((inside, empty), dim=1), torch.cat((empty, outside), dim=1)
    ).mean()
