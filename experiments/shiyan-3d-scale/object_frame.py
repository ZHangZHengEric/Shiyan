"""Center objects photographed against a confidently uniform background."""

import torch
from torch.nn import functional as F

from shiyan.three_d import IMAGE_PADDING_VALUE


def uniform_background_foreground(rgb):
    _, _, height, width = rgb.shape
    padding = IMAGE_PADDING_VALUE / 127.5 - 1
    content = (rgb - padding).abs().amax(dim=1) > 0.001
    columns, rows = content.any(dim=1), content.any(dim=2)
    x = torch.arange(width, device=rgb.device)
    y = torch.arange(height, device=rgb.device)
    left = torch.where(columns, x, width).amin(dim=1).clamp(max=width - 1)
    right = torch.where(columns, x, 0).amax(dim=1)
    top = torch.where(rows, y, height).amin(dim=1).clamp(max=height - 1)
    bottom = torch.where(rows, y, 0).amax(dim=1)
    inside = ((x >= left[:, None]) & (x <= right[:, None]))[:, None, :] & (
        (y >= top[:, None]) & (y <= bottom[:, None])
    )[:, :, None]
    edge = inside & (
        ((x == left[:, None]) | (x == right[:, None]))[:, None, :]
        | ((y == top[:, None]) | (y == bottom[:, None]))[:, :, None]
    )
    index = torch.arange(len(rgb), device=rgb.device)
    # Use an actual corner color, then verify that it dominates the viewport border.
    background = rgb[index, :, top, left][:, :, None, None]
    same = (rgb - background).abs().amax(dim=1) < 0.035
    foreground = inside & ~same
    confidence = (same & edge).sum(dim=(1, 2)) >= 0.85 * edge.sum(dim=(1, 2))
    return foreground, confidence & (foreground.sum(dim=(1, 2)) >= 64)


def frame_objects(
    images,
    present,
    surface_maps=None,
    *,
    foreground_override=None,
    minimum_crop_fraction=0.0,
    return_context=False,
):
    batch, views, _, height, width = images.shape
    valid = present.flatten()
    rgb = images.flatten(0, 1)[valid]
    if foreground_override is None:
        foreground, use_crop = uniform_background_foreground(rgb)
    else:
        if foreground_override.shape != (batch, views, height, width):
            raise ValueError(
                "foreground override must match all view and pixel dimensions"
            )
        foreground = foreground_override.flatten(0, 1)[valid]
        use_crop = foreground.sum(dim=(1, 2)) >= 64
    x = torch.arange(width, device=rgb.device)
    y = torch.arange(height, device=rgb.device)
    fx, fy = foreground.any(dim=1), foreground.any(dim=2)
    xmin = torch.where(fx, x, width).amin(dim=1)
    xmax = torch.where(fx, x, 0).amax(dim=1)
    ymin = torch.where(fy, y, height).amin(dim=1)
    ymax = torch.where(fy, y, 0).amax(dim=1)
    extent = torch.maximum(xmax - xmin + 1, ymax - ymin + 1)
    span = (extent * 1.25).clamp(min=max(8, minimum_crop_fraction * max(height, width)))
    transform = rgb.new_zeros(len(rgb), 2, 3)
    transform[:, 0, 0] = span / width
    transform[:, 1, 1] = span / height
    transform[:, 0, 2] = (xmin + xmax + 1) / width - 1
    transform[:, 1, 2] = (ymin + ymax + 1) / height - 1
    grid = F.affine_grid(transform, rgb.shape, align_corners=False)
    clean = torch.where(foreground[:, None], rgb, 0)
    framed = F.grid_sample(clean, grid, align_corners=False)
    output = images.flatten(0, 1).clone()
    output[valid] = torch.where(use_crop[:, None, None, None], framed, rgb)
    output = output.reshape(batch, views, 3, height, width)
    if return_context:
        extent_x = (xmax - xmin + 1).clamp_min(1)
        extent_y = (ymax - ymin + 1).clamp_min(1)
        context = torch.stack(
            (
                transform[:, 0, 2],
                transform[:, 1, 2],
                (span / max(height, width)).log(),
                (extent_x / extent_y).log(),
                foreground.float().mean(dim=(1, 2)),
                use_crop.to(rgb.dtype),
            ),
            dim=-1,
        )
        context = context.masked_fill(~use_crop[:, None], 0)
    if surface_maps is None:
        return (output, context) if return_context else output
    aligned = surface_maps.flatten(0, 1).clone()
    labels = aligned[valid]
    grid = F.affine_grid(transform, labels.shape, align_corners=False)
    projected = F.grid_sample(labels, grid, align_corners=False)
    xyz, coverage = projected[:, :3], projected[:, 3:]
    supported = coverage >= 0.5
    normalized = torch.where(supported, xyz / coverage.clamp_min(1e-6), 0)
    framed_labels = torch.cat((normalized, supported.to(xyz.dtype)), dim=1)
    aligned[valid] = torch.where(use_crop[:, None, None, None], framed_labels, labels)
    aligned = aligned.reshape_as(surface_maps)
    return (output, aligned, context) if return_context else (output, aligned)
