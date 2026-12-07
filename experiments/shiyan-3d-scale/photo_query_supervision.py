"""Match material queries to actually visible photo patches during training."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def photo_query_patch_targets(points, maps, present, patch_side):
    batch, views, channels, height, width = maps.shape
    if channels != 4 or height != width or height % patch_side:
        raise ValueError("visible XYZ maps must align with the photo patch grid")
    subpatch = height // patch_side
    rays_per_patch = subpatch**2
    rays = (
        maps.reshape(batch, views, 4, patch_side, subpatch, patch_side, subpatch)
        .permute(0, 1, 3, 5, 4, 6, 2)
        .reshape(batch, views, patch_side**2, rays_per_patch, 4)
    )
    visible = (rays[..., 3] > 0.5) & present[:, :, None, None]
    xyz = rays[..., :3].flatten(1, 3)
    distances = torch.cdist(points.float(), xyz.float())
    nearby = (distances <= 0.075) & visible.flatten(1)[:, None]
    positive = nearby.reshape(
        batch, points.shape[1], views * patch_side**2, rays_per_patch
    ).any(-1)
    supported = positive.any(-1)
    targets = F.pad(positive, (1, 0), value=False)
    targets[..., 0] = ~supported
    return targets, supported


def photo_query_alignment_loss(
    reader, features, points, base_color, memory, maps, present
):
    keys, _, allowed = memory
    targets, supported = photo_query_patch_targets(
        points, maps, present, reader.patch_side
    )
    queries = reader.query(torch.cat((features, points, base_color), dim=-1))
    logits = (queries.float() @ keys.float().transpose(-1, -2)) * keys.shape[-1] ** -0.5
    logits = logits.masked_fill(~allowed[:, None], -torch.inf)
    normalizer = logits.logsumexp(-1)
    selected = logits.masked_fill(~targets, -torch.inf).logsumexp(-1)
    return ((normalizer - selected) * supported).sum() / supported.sum().clamp_min(1)


def photo_query_patch_albedo_loss(memory, target, present):
    """Supervise the same RGB values read by material attention at inference."""
    _, values, _ = memory
    rgb = values[:, 1:, -4:-1].reshape(*target.shape[:-1], 3)
    valid = (target[..., 3] > 0.5) & present[..., None]
    error = (rgb - target[..., :3]).abs().mean(dim=-1)
    return (error * valid).sum() / valid.sum().clamp_min(1)
