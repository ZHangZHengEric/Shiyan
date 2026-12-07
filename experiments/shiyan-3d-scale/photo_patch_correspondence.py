"""Supervise geometry attention with calibrated training-image surface hits."""

import torch
from torch.nn import functional as F

from visible_geometry_rays import photo_pixel_rays


def cell_centers(side, like):
    return (torch.arange(side, device=like.device, dtype=like.dtype) + 0.5) * (
        2 / side
    ) - 1


@torch.no_grad()
def patch_ray_hits(maps, cameras, dimensions, image_size, present, crop, patch_side):
    """Map stored first-hit depths and raw pixel centers to framed RGB tokens."""
    origin, forward, directions, photographed = photo_pixel_rays(
        maps, cameras, dimensions, image_size
    )
    target_depth = ((cameras[..., 4:7].clamp(-0.3, 0.3) - origin) * forward).sum(-1)
    near = maps[:, :, 0].flatten(-2)
    xyz = (
        origin[..., None, :] + directions * (target_depth[..., None] + near)[..., None]
    )
    valid = (
        photographed
        & present[..., None]
        & (maps[:, :, 3].flatten(-2) > 0.5)
        & (xyz.abs().amax(dim=-1) <= 1)
    )
    height, width = maps.shape[-2:]
    y, x = torch.meshgrid(
        cell_centers(height, maps), cell_centers(width, maps), indexing="ij"
    )
    raw_xy = torch.stack((x, y), dim=-1).reshape(-1, 2)
    xy = (raw_xy - crop[..., None, :2]) / crop[..., None, 2:3].exp()
    pixels = ((xy + 1) * (patch_side / 2)).floor().long()
    valid &= ((pixels >= 0) & (pixels < patch_side)).all(dim=-1)
    token = pixels[..., 1] * patch_side + pixels[..., 0]
    return xyz, token.masked_fill(~valid, 0), valid


def choose_queries(supported, generator):
    choices = torch.rand(supported.shape, device=supported.device, generator=generator)
    indices = (
        choices.masked_fill(~supported, -1)
        .topk(min(48, supported.shape[1]), dim=1)
        .indices
    )
    return indices, supported.gather(1, indices)


def dense_query_targets(xyz, valid, token, side, total, generator):
    axis = cell_centers(side, xyz)
    query = torch.cartesian_prod(axis, axis, axis)[None].expand(len(xyz), -1, -1)
    near = (torch.cdist(query, xyz) <= (3.0**0.5 / side)) & valid[:, None]
    indices, supported = choose_queries(near.any(dim=-1), generator)
    selected = near.gather(1, indices[..., None].expand(-1, -1, xyz.shape[1]))
    positive = xyz.new_zeros(len(xyz), indices.shape[1], total)
    positive.scatter_add_(2, token[:, None].expand_as(selected), selected.to(xyz.dtype))
    return indices, supported, positive > 0


def sparse_query_targets(xyz, valid, token, side, total, generator):
    # A ray hit is within half a cell diagonal of at most eight grid centers.
    coordinate = (xyz + 1) * (side / 2) - 0.5
    lower = coordinate.floor().long()
    offsets = torch.arange(2, device=xyz.device)
    corners = lower[..., None, :] + torch.cartesian_prod(offsets, offsets, offsets)
    in_range = ((corners >= 0) & (corners < side)).all(dim=-1)
    within = (corners - coordinate[..., None, :]).square().sum(dim=-1) <= 0.75
    usable = in_range & within & valid[..., None]
    x, y, z = corners.clamp(0, side - 1).unbind(dim=-1)
    sites = ((x * side + y) * side + z).flatten(1)
    usable = usable.flatten(1)
    support = torch.zeros((len(xyz), side**3), device=xyz.device, dtype=torch.int32)
    support.scatter_add_(1, sites, usable.int())
    indices, supported = choose_queries(support > 0, generator)
    count = indices.shape[1]
    slots = support.new_zeros(support.shape)
    slots.scatter_(
        1,
        indices,
        torch.arange(1, count + 1, device=xyz.device, dtype=slots.dtype)[
            None
        ].expand_as(indices),
    )
    chosen = slots.gather(1, sites)
    destination = (chosen.long() - 1).clamp_min(0) * total + token.repeat_interleave(
        8, dim=1
    )
    evidence = support.new_zeros((len(xyz), count * total))
    evidence.scatter_add_(1, destination, (usable & (chosen > 0)).int())
    return indices, supported, evidence.reshape(len(xyz), count, total) > 0


class PatchCorrespondence:
    """Score the same projected queries and keys as reconstruction attention."""

    @torch.no_grad()
    def __init__(
        self,
        rays,
        present,
        side,
        patch_side,
        generator,
        full_image_share=0.0,
        *,
        sparse=False,
    ):
        xyz, token, valid = rays
        batch, views, _, _ = xyz.shape
        per_view = patch_side**2
        total = views * per_view
        valid = valid & present[..., None]
        token = (
            token + torch.arange(views, device=xyz.device)[None, :, None] * per_view
        ).flatten(1)
        build = sparse_query_targets if sparse else dense_query_targets
        self.indices, self.supported, self.positive = build(
            xyz.flatten(1, 2), valid.flatten(1), token, side, total, generator
        )
        foreground = xyz.new_zeros(batch, total)
        foreground.scatter_add_(1, token, valid.flatten(1).to(xyz.dtype))
        self.foreground = foreground > 0
        self.available = present.repeat_interleave(per_view, dim=1)
        self.full_image_share = full_image_share
        self.costs = []

    def observe(self, attention, queries, keys):
        batch, tokens, width = keys.shape
        heads = attention.num_heads
        head_width = width // heads
        query = queries.gather(1, self.indices[..., None].expand(-1, -1, width))
        q = F.linear(
            query, attention.in_proj_weight[:width], attention.in_proj_bias[:width]
        )
        k = F.linear(
            keys,
            attention.in_proj_weight[width : 2 * width],
            attention.in_proj_bias[width : 2 * width],
        )
        q = q.float().reshape(batch, -1, heads, head_width).transpose(1, 2)
        k = k.float().reshape(batch, tokens, heads, head_width).permute(0, 2, 3, 1)
        logits = (q @ k) * head_width**-0.5
        # Unsupported rows are excluded from the reduction and kept finite for backward.
        safe_foreground = self.foreground[:, None] | ~self.supported[..., None]
        safe_positive = self.positive | ~self.supported[..., None]
        normalizer = logits.masked_fill(
            ~safe_foreground[:, None], -torch.inf
        ).logsumexp(-1)
        local = logits.masked_fill(~safe_positive[:, None], -torch.inf).logsumexp(-1)
        log_heads = logits.new_tensor(heads).log()
        log_mass = (local - normalizer).logsumexp(1) - log_heads
        if self.full_image_share:
            full_norm = logits.masked_fill(
                ~self.available[:, None, None], -torch.inf
            ).logsumexp(-1)
            full_log_mass = (local - full_norm).logsumexp(1) - log_heads
            log_mass = torch.lerp(log_mass, full_log_mass, self.full_image_share)
        self.costs.append(
            -(log_mass * self.supported).sum() / self.supported.sum().clamp_min(1)
        )

    def loss(self):
        return torch.stack(self.costs).mean()
