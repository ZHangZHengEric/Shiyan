"""Bind signed interior-gap brackets to the actual selected input views."""

import numpy as np
import torch
from torch.nn import functional as F

from shiyan.three_d.data import file_digest


SAMPLES = (
    "near_solid",
    "near_boundary",
    "near_empty",
    "gap_middle",
    "far_empty",
    "far_boundary",
    "far_solid",
)


class PhotoRayGapTargets:
    def __init__(
        self, archive_path, manifest_path, records, view_count, visibility_path=None
    ):
        with np.load(archive_path, allow_pickle=False) as archive:
            if (
                archive["target_format"].item() != "photo-ray-gap-brackets-v1"
                or archive["manifest_sha256"].item() != file_digest(manifest_path)
                or tuple(archive["sample_names"].tolist()) != SAMPLES
            ):
                raise ValueError(
                    "Photo ray gap archive does not match this training dataset"
                )
            digests = archive["digests"].tolist()
            points, valid = archive["points"], archive["valid"]
        order = {digest: i for i, digest in enumerate(digests)}
        dataset_digests = [row["digest"] for row, _ in records]
        if (
            len(order) != len(digests)
            or set(order) != set(dataset_digests)
            or points.ndim != 5
            or points.shape[:2] != (len(digests), view_count)
            or points.shape[-2:] != (len(SAMPLES), 3)
            or not points.shape[2]
            or valid.dtype != np.bool_
            or valid.shape != points.shape[:3]
            or not valid.any()
            or not np.isfinite(points).all()
            or np.abs(points).max() > 1
        ):
            raise ValueError(
                "Invalid photo ray gap coordinates or training asset roster"
            )
        self.offsets = torch.tensor([order[digest] for digest in dataset_digests])
        self.points = torch.from_numpy(points)
        self.valid = torch.from_numpy(valid)
        self.visibility = None
        if visibility_path is not None:
            with np.load(visibility_path, allow_pickle=False) as archive:
                if (
                    archive["target_format"].item() != "photo-ray-gap-visibility-v1"
                    or archive["gap_targets_sha256"].item() != file_digest(archive_path)
                    or archive["digests"].tolist() != digests
                ):
                    raise ValueError(
                        "Photo visibility does not match this ray gap archive"
                    )
                visibility = archive["support"]
            if (
                visibility.dtype != np.uint64
                or visibility.shape != (*valid.shape, 2)
                or (visibility[~valid] != 0).any()
            ):
                raise ValueError(
                    "Invalid endpoint visibility or visibility on padded gaps"
                )
            self.visibility = torch.from_numpy(visibility.view(np.int64))

    def select(self, training_indices, view_indices, device):
        offsets = self.offsets[training_indices, None]
        views = view_indices.clamp_min(0)
        points = self.points[offsets, views].to(device, dtype=torch.float32)
        valid = (self.valid[offsets, views] & (view_indices >= 0)[..., None]).to(device)
        return points, valid

    def select_visibility(self, training_indices, view_indices, device):
        if self.visibility is None:
            return None
        return self.visibility[
            self.offsets[training_indices, None], view_indices.clamp_min(0)
        ].to(device)


def gaps_supported_by_photos(visibility, view_indices, present):
    # Cached photo indices within each sample are distinct; summing the
    # selected bits is therefore equivalent to their bitwise union.
    selected = present & (view_indices >= 0)
    bits = torch.ones_like(view_indices) << view_indices.clamp_min(0)
    bits = bits.masked_fill(~selected, 0).sum(1)
    return ((visibility & bits[:, None, None, None]) != 0).all(-1)


def photo_ray_gap_loss(logits, slope, points, valid, *, robust=False):
    """Enforce both surfaces and signed probes without filling the gap."""
    scale = 0.004
    signed = -logits / (slope.detach().clamp_min(25) * scale)
    boundaries = signed[..., (1, 5)]
    zero = F.smooth_l1_loss(
        boundaries, torch.zeros_like(boundaries), beta=0.5, reduction="none"
    ).mean(-1)
    faces = points[..., (1, 5), :]
    probes = points[..., (0, 2, 3, 4, 6), :]
    margin = (0.35 / scale) * (probes[..., None, :] - faces[..., None, :, :]).norm(
        dim=-1
    ).amin(-1)
    margin = margin.clamp_max(1)
    sign = signed.new_tensor((-1, 1, 1, 1, -1))
    mismatch = (margin - signed[..., (0, 2, 3, 4, 6)] * sign).clamp_min(0)
    signed_cost = 0.5 * (mismatch[..., (0, 4)].mean(-1) + mismatch[..., 1:4].mean(-1))
    per_gap = zero + signed_cost
    if robust:
        per_gap = torch.log1p(per_gap)
    cost = (per_gap * valid).flatten(1).sum(-1)
    count = valid.flatten(1).sum(-1)
    return (cost / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)
