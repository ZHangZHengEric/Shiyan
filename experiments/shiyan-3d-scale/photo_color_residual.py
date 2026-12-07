"""Carry nearby projected color corrections into unobserved surface texels."""

import torch
from torch.nn import functional as F

from projected_color import blend_projected_colors, linear_rgb, surface_cloud
from refine_appearance import display_rgb


def photo_color_residual(model, field, side=64):
    if not field.projected_views:
        return None
    surface = surface_cloud(field.volume, side=side)
    if len(surface) == 0:
        return None
    points = surface[None]
    prior = model.material_prior(field, points)
    observed, support = blend_projected_colors(
        prior, points, field.projected_views, field.volume, return_evidence=True
    )
    residual = (observed - display_rgb(prior[0, :, :3])).clamp(-0.2, 0.2)
    reliable = support[:, 0] >= 0.01
    indices = (
        ((surface[reliable] + 1) * ((side - 1) / 2)).round().long().clamp(0, side - 1)
    )
    cells = (indices[:, 0] * side + indices[:, 1]) * side + indices[:, 2]
    residuals = residual[reliable]
    values = torch.cat((residuals, torch.ones_like(residuals[:, :1])), dim=-1)
    grid = residual.new_zeros((side**3, 4))
    grid.index_add_(0, cells, values)
    grid = grid.reshape(side, side, side, 4).permute(3, 0, 1, 2)[None]
    return F.avg_pool3d(grid, 3, stride=1, padding=1)


def apply_photo_color_residual(prior, projected, points, grid):
    if grid is None:
        return projected
    coordinates = points[..., [2, 1, 0]][:, :, None, None]
    nearby = F.grid_sample(grid, coordinates, align_corners=True)
    nearby = nearby[:, :, :, 0, 0].transpose(1, 2)
    support = nearby[..., 3:]
    estimate = nearby[..., :3] / support.clamp_min(1e-6)
    # Keep direct photo estimates and require several nearby samples before applying
    # the full correction strength. No compatible evidence means no color change.
    unsupported = (prior[..., :3] == projected[..., :3]).all(dim=-1, keepdim=True)
    influence = (9 * support).clamp(max=0.5)
    corrected = (display_rgb(projected[..., :3]) + influence * estimate).clamp(0, 1)
    color = torch.where(
        unsupported & (support > 0), linear_rgb(corrected), projected[..., :3]
    )
    return torch.cat((color, projected[..., 3:]), dim=-1)
