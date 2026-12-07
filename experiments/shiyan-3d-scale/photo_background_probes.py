"""Give reliable observed background more of the uniform negative probe weight."""

import torch
import torch.nn.functional as F

from shiyan.three_d.camera import project_points_with_depth


@torch.no_grad()
def photo_background_probes(points, ray_maps, cameras, dimensions, image_size):
    """Project world probes into the raw, padded interval maps before RGB framing."""
    xy, depth = project_points_with_depth(points, cameras)
    width_height = dimensions.float()
    viewport = (
        width_height
        * (image_size / width_height.amax(dim=-1, keepdim=True).clamp_min(1))
    ).round() / image_size
    # Keep a full reference pixel away from the map and the foreground silhouette.
    margin = xy.new_tensor((2 / ray_maps.shape[-1], 2 / ray_maps.shape[-2]))
    valid = ((xy.abs() < viewport[:, :, None] - margin).all(-1)) & (depth > 0)
    occupied = ray_maps[:, :, 3].flatten(0, 1).unsqueeze(1) > 0.5
    dilated = F.max_pool2d(occupied.to(xy.dtype), 3, stride=1, padding=1)
    hits = F.grid_sample(
        dilated, xy.flatten(0, 1).unsqueeze(2), mode="nearest", align_corners=False
    )[:, 0, :, 0].reshape_as(valid)
    return valid & (hits < 0.5)


def background_negative_weights(background, occupied, present, share):
    negative = ~occupied.bool()
    certified = negative & (background & present[..., None]).any(dim=1)
    available = certified.sum(dim=-1, keepdim=True)
    redistribution = negative.sum(dim=-1, keepdim=True) / available.clamp_min(1)
    return torch.where(
        available > 0, (1 - share) + share * redistribution * certified, 1.0
    )
