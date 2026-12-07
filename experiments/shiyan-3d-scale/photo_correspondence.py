"""Supervise view-invariant image descriptors from matching surface coordinates."""

import torch
from torch.nn import functional as F


def directional_loss(similarity, positive, negative):
    active = positive.any(dim=-1) & negative.any(dim=-1)
    candidates = similarity.masked_fill(~(positive | negative), -1e4)
    correct = similarity.masked_fill(~positive, -1e4)
    error = candidates.logsumexp(dim=-1) - correct.logsumexp(dim=-1)
    return torch.where(active, error, 0).sum(), active.sum()


def correspondence_loss(features, canonical_maps, present):
    batch_size, views = present.shape
    eligible = present.sum(dim=1) >= 2
    if views < 2 or not eligible.any():
        return features.sum() * 0
    # Each training iteration compares another pair among the available views.
    pairs = (
        torch.rand_like(present, dtype=torch.float32)
        .masked_fill(~present, -1)
        .topk(2, dim=1)
        .indices
    )
    batch = torch.arange(batch_size, device=present.device)[eligible, None]
    pairs = pairs[eligible]
    offsets = present.flatten().long().cumsum(dim=0).reshape_as(present) - 1
    selected = features[offsets[batch, pairs]].flatten(-2).transpose(-1, -2)
    selected = F.normalize(selected.float(), dim=-1, eps=1e-4)
    target = canonical_maps[batch, pairs].flatten(-2).transpose(-1, -2)
    surfaces = target[..., :3]
    similarity = (selected[:, 0] @ selected[:, 1].transpose(-1, -2)) / 0.12
    distance = torch.cdist(surfaces[:, 0].float(), surfaces[:, 1].float())
    visible = (target[:, 0, :, None, 3] > 0.5) & (target[:, 1, None, :, 3] > 0.5)
    positive = visible & (distance <= 0.065)
    negative = visible & (distance >= 0.15)
    forward, anchors = directional_loss(similarity, positive, negative)
    reverse, partners = directional_loss(
        similarity.transpose(-1, -2),
        positive.transpose(-1, -2),
        negative.transpose(-1, -2),
    )
    return (forward + reverse) / (anchors + partners).clamp_min(1)
