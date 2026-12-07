"""Camera targets and differentiable sampling of projected image features."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import IMAGE_PADDING_VALUE


@dataclass(frozen=True)
class PixelConditionedField:
    planes: torch.Tensor
    maps: torch.Tensor
    cameras: torch.Tensor
    image_present: torch.Tensor
    predicted_cameras: torch.Tensor
    depth_maps: torch.Tensor | None = None
    depth_viewport: torch.Tensor | None = None
    material_photo_adjustment: torch.Tensor | None = None
    material_color_memory: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @property
    def device(self):
        return self.planes.device


def camera_targets(camera, dimensions):
    yaw, elevation, distance = camera[..., :3].unbind(-1)
    aspect = dimensions.amin(dim=-1) / dimensions.amax(dim=-1)
    return torch.cat(
        (
            torch.stack((yaw.cos(), yaw.sin(), elevation, distance - 2.7), dim=-1),
            camera[..., 3:6],
            aspect.unsqueeze(-1) - 1,
        ),
        dim=-1,
    )


def camera_origins(cameras):
    heading = F.normalize(cameras[..., :2], dim=-1, eps=1e-5)
    cos_yaw, sin_yaw = heading.unbind(-1)
    elevation = cameras[..., 2].clamp(-1.2, 1.2)
    distance = (cameras[..., 3] + 2.7).clamp(1.8, 4)
    return distance.unsqueeze(-1) * torch.stack(
        (cos_yaw * elevation.cos(), elevation.sin(), sin_yaw * elevation.cos()), dim=-1
    )


def camera_frame(cameras):
    target = cameras[..., 4:7].clamp(-0.3, 0.3)
    origin = camera_origins(cameras)
    forward = F.normalize(target - origin, dim=-1, eps=1e-5)
    up_axis = forward.new_tensor([0, 1, 0]).expand_as(forward)
    right = F.normalize(torch.linalg.cross(forward, up_axis), dim=-1, eps=1e-5)
    up = torch.linalg.cross(right, forward)
    return origin, forward, right, up


def project_points_with_depth(points, cameras):
    origin, forward, right, up = camera_frame(cameras)
    aspect = (1 + cameras[..., 7]).clamp(0.25, 1)
    delta = points[:, None] - origin[:, :, None]
    basis = torch.stack((right, -up, forward), dim=-1)
    horizontal, vertical, depth = (delta @ basis).unbind(-1)
    scale = (2 / 0.9) * aspect[:, :, None] / depth.clamp(min=0.1)
    coordinates = torch.stack((horizontal * scale, vertical * scale), dim=-1)
    return coordinates, depth


def project_points(points, cameras):
    coordinates, depth = project_points_with_depth(points, cameras)
    return coordinates, depth > 0


def image_viewport(pixels):
    padding = IMAGE_PADDING_VALUE / 127.5 - 1
    nonpadding = (pixels - padding).abs().amax(dim=1) > 1e-4
    content = nonpadding.any(dim=1, keepdim=True) & nonpadding.any(dim=2, keepdim=True)
    empty = ~nonpadding.flatten(1).any(dim=1)[:, None, None]
    return F.max_pool2d((content | empty).unsqueeze(1).to(pixels.dtype), 4)


def sample_pixels(field, points):
    grid, depth = project_points_with_depth(points, field.cameras)
    batch, views, count, _ = grid.shape
    hits = (grid.abs() <= 1).all(dim=-1) & (depth > 0) & field.image_present[:, :, None]
    maps = field.maps
    if field.depth_maps is not None:
        maps = torch.cat((maps, field.depth_maps, field.depth_viewport), dim=2)
    samples = F.grid_sample(
        maps.flatten(0, 1),
        grid.flatten(0, 1).unsqueeze(2),
        align_corners=False,
    )
    samples = samples.reshape(batch, views, maps.shape[2], count).transpose(-1, -2)
    parts = []
    if field.depth_maps is not None:
        samples, depth_samples = samples.split((field.maps.shape[2], 3), dim=-1)
        predicted_depth, mask_logit, viewport = depth_samples.unbind(-1)
        hits = hits & (viewport > 0.5)
        weights = hits.unsqueeze(-1)
        delta = (depth - predicted_depth).clamp(-1, 1)
        foreground = mask_logit.sigmoid()
        near = foreground * (-8 * delta.abs()).exp()
        free = 1 - foreground * (delta / 0.06).sigmoid()
        evidence = torch.stack((delta * foreground, near, free), dim=-1)
        parts.append((evidence * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1))
        weights = weights * (0.25 + 0.75 * near.unsqueeze(-1))
    else:
        weights = hits.unsqueeze(-1)
    pooled = (samples * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)
    coverage = hits.sum(dim=1) / field.image_present.sum(dim=1, keepdim=True).clamp(
        min=1
    )
    return torch.cat((pooled, coverage.unsqueeze(-1), *parts), dim=-1)
