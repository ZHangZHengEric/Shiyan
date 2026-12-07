"""Use first-hit surface positions and confirmed free space during training."""

import torch
from torch import nn
from torch.nn import functional as F

from shiyan.three_d.camera import camera_frame, camera_origins


class RayPatchProjection(nn.Module):
    """Let each coarse 3D site read a single image's spatial feature map."""

    def __init__(self, side):
        super().__init__()
        self.patch_features = nn.Conv2d(96, 32, 1)
        self.query = nn.Linear(32, 32)
        self.key = nn.Linear(32, 32)
        self.value = nn.Linear(32, 32)
        self.sites = nn.Parameter(torch.randn(side**3, 32) * 0.15)
        self.pixels = nn.Parameter(torch.randn(8**2, 32) * 0.15)
        self.output = nn.Linear(32, 32)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, code, features):
        sites = code.flatten(2).transpose(1, 2)
        patches = self.patch_features(F.adaptive_avg_pool2d(features, 8))
        patches = patches.flatten(2).transpose(1, 2)
        queries = F.layer_norm(self.query(sites) + self.sites, (32,))
        keys = F.layer_norm(self.key(patches) + self.pixels, (32,))
        values = self.value(patches)
        spatial = F.scaled_dot_product_attention(
            queries[:, None], keys[:, None], values[:, None]
        )[:, 0]
        update = self.output(spatial).transpose(1, 2).reshape_as(code)
        return code + update


class ViewRayFusion(nn.Module):
    """Fuse per-image boundary and free-space predictions in canonical coordinates."""

    def __init__(self, side, patch_input=False):
        super().__init__()
        self.side = side
        self.evidence = nn.Sequential(
            nn.ConvTranspose3d(32, 12, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose3d(12, 8, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(8, 2, 3, padding=1),
        )
        self.update = nn.Sequential(
            nn.Conv3d(8, 32, 3, padding=1), nn.GELU(), nn.Conv3d(32, 32, 1)
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)
        self.patch_projection = RayPatchProjection(side) if patch_input else None

    def predict(self, codes, features=None):
        volume = codes.reshape(-1, 32, self.side, self.side, self.side)
        if self.patch_projection is not None:
            if features is None:
                raise ValueError("ray patch projection requires spatial image features")
            volume = self.patch_projection(volume, features)
        return self.evidence(volume)

    def forward(self, logits, present):
        probabilities = logits.sigmoid()
        pooled = torch.cat(
            (
                F.avg_pool3d(probabilities, 4, stride=4),
                F.max_pool3d(probabilities, 4, stride=4),
            ),
            dim=1,
        )
        batch, views = present.shape
        padded = pooled.new_zeros(batch * views, *pooled.shape[1:])
        padded[present.flatten()] = pooled
        padded = padded.reshape(batch, views, *pooled.shape[1:])
        average = padded.sum(dim=1) / present.sum(dim=1)[:, None, None, None, None]
        maximum = padded.amax(dim=1)
        return self.update(torch.cat((average, maximum), dim=1))


def sample_ray_evidence(evidence, points):
    grid = points[..., [2, 1, 0]].flatten(1, 2)[:, :, None, None]
    sampled = F.grid_sample(evidence, grid, align_corners=True)
    return sampled[..., 0, 0].reshape(len(points), 2, *points.shape[1:-1])


def per_view_ray_loss(evidence, present, rays, valid, background, background_valid):
    observed = rays[present]
    hit = sample_ray_evidence(evidence, observed)
    empty = sample_ray_evidence(evidence, background[present])
    support = valid[present]
    clearance = (observed[..., 1:, :] - observed[..., :1, :]).norm(dim=-1)
    separated = support[..., 1:] & (clearance >= 0.085)
    hit_cost = F.softplus(-hit[:, 0, :, 0]) + F.softplus(hit[:, 1, :, 0])
    free_cost = F.softplus(hit[:, 0, :, 1:]) + F.softplus(-hit[:, 1, :, 1:])
    background_cost = F.softplus(empty[:, 0]) + F.softplus(-empty[:, 1])
    return (
        masked_ray_mean(hit_cost, support[..., 0])
        + 0.5 * masked_ray_mean(free_cost, separated)
        + 0.5 * masked_ray_mean(background_cost, background_valid[present])
    )


def ray_sample_indices(eligible, count, generator):
    scores = torch.rand(eligible.shape, device=eligible.device, generator=generator)
    return (
        scores.masked_fill(~eligible, -1)
        .topk(min(count, eligible.shape[-1]), dim=-1)
        .indices
    )


def sample_visible_rays(
    maps,
    cameras,
    count=64,
    generator=None,
    *,
    near_steps=(0.0, 0.018, 0.04, 0.09, 0.18),
):
    labels = maps.flatten(-2).transpose(-1, -2)
    visible = labels[..., 3] > 0.5
    indices = ray_sample_indices(visible, count, generator)
    hits = labels[..., :3].gather(-2, indices[..., None].expand(-1, -1, -1, 3))
    supported = visible.gather(-1, indices)
    displacement = camera_origins(cameras)[:, :, None] - hits
    to_camera = F.normalize(displacement, dim=-1)
    clearance = torch.where(to_camera >= 0, 1 - hits, 1 + hits)
    exit_distances = clearance / to_camera.abs().clamp_min(1e-6)
    available = torch.minimum(exit_distances.amin(dim=-1), displacement.norm(dim=-1))
    nearby = maps.new_tensor(near_steps).expand(*hits.shape[:-1], -1)
    along_ray = available[..., None] * maps.new_tensor([0.18, 0.42, 0.68, 0.88])
    steps = torch.cat((nearby, along_ray), dim=-1)
    points = hits[..., None, :] + to_camera[..., None, :] * steps[..., None]
    in_cube = points.abs().amax(dim=-1) <= 1
    return points, supported[..., None] & in_cube & (steps <= available[..., None])


def photo_pixel_rays(maps, cameras, dimensions, image_size):
    height, width = maps.shape[-2:]
    photographed = (dimensions > 0).all(dim=-1)
    resized = (
        (dimensions * (image_size / dimensions.amax(dim=-1, keepdim=True).clamp_min(1)))
        .round()
        .clamp_min(1)
    )
    viewport_w, viewport_h = resized.unbind(dim=-1)
    row, col = torch.meshgrid(
        (torch.arange(height, device=maps.device) + 0.5) * image_size / height,
        (torch.arange(width, device=maps.device) + 0.5) * image_size / width,
        indexing="ij",
    )
    x = col.flatten() - ((image_size - viewport_w) // 2)[..., None]
    y = row.flatten() - ((image_size - viewport_h) // 2)[..., None]
    in_image = (
        (x >= 0) & (x < viewport_w[..., None]) & (y >= 0) & (y < viewport_h[..., None])
    )
    pitch = (0.9 / resized.amin(dim=-1))[..., None]
    horizontal = (x - viewport_w[..., None] / 2) * pitch
    vertical = (viewport_h[..., None] / 2 - y) * pitch
    origin, forward, right, up = camera_frame(cameras)
    directions = (
        forward[..., None, :]
        + horizontal[..., None] * right[..., None, :]
        + vertical[..., None] * up[..., None, :]
    )
    return origin, forward, directions, in_image & photographed[..., None]


def sample_background_rays(
    maps, cameras, dimensions, image_size, count=64, generator=None
):
    origin, _, directions, photographed = photo_pixel_rays(
        maps, cameras, dimensions, image_size
    )
    direction_safe = torch.where(directions.abs() >= 1e-6, directions, 1e-6)
    low = (-1 - origin[..., None, :]) / direction_safe
    high = (1 - origin[..., None, :]) / direction_safe
    start = torch.minimum(low, high).amax(dim=-1).clamp_min(0)
    end = torch.maximum(low, high).amin(dim=-1)
    background = maps[:, :, 3].flatten(-2) <= 0.5
    eligible = background & photographed & (end > start)
    indices = ray_sample_indices(eligible, count, generator)
    valid = eligible.gather(-1, indices)
    start = start.gather(-1, indices).masked_fill(~valid, 0)
    end = end.gather(-1, indices).masked_fill(~valid, 0)
    directions = directions.gather(-2, indices[..., None].expand(-1, -1, -1, 3))
    fractions = maps.new_tensor([0.12, 0.3, 0.5, 0.7, 0.88])
    distance = torch.lerp(start[..., None], end[..., None], fractions)
    points = origin[..., None, None, :] + directions[..., None, :] * distance[..., None]
    return points, valid[..., None].expand_as(distance)


def sample_photo_interval_brackets(
    maps, cameras, dimensions, image_size, count=64, generator=None
):
    """Return front and back boundary points and nearby signed probes on input rays."""
    origin, forward, directions, photographed = photo_pixel_rays(
        maps, cameras, dimensions, image_size
    )
    labels = maps.flatten(-2).transpose(-1, -2)
    eligible = photographed & (labels[..., 3] > 0.5) & (labels[..., 1] > labels[..., 0])
    indices = ray_sample_indices(eligible, count, generator)
    valid = eligible.gather(-1, indices)
    first, last, occupied, _ = labels.gather(
        -2, indices[..., None].expand(-1, -1, -1, 4)
    ).unbind(-1)
    span = last - first
    offset = (0.25 * span).clamp(0, 0.012)
    outside = offset.clamp_min(0.002)
    depths = torch.stack(
        (first, last, first - outside, last + outside, first + offset, last - offset),
        dim=-1,
    )
    target_depth = ((cameras[..., 4:7].clamp(-0.3, 0.3) - origin) * forward).sum(-1)
    rays = directions.gather(-2, indices[..., None].expand(-1, -1, -1, 3))
    points = (
        origin[..., None, None, :]
        + rays[..., None, :] * (target_depth[..., None, None] + depths)[..., None]
    )
    valid_points = valid[..., None] & (points.abs().amax(dim=-1) <= 1)
    inside_supported = (occupied >= 0.995 * span) & (offset >= 0.001)
    mask = torch.cat(
        (valid_points[..., :4], valid_points[..., 4:] & inside_supported[..., None]),
        dim=-1,
    )
    return points, mask


def photo_interval_boundary_loss(logits, valid):
    boundary = F.smooth_l1_loss(
        logits[..., :2], torch.zeros_like(logits[..., :2]), reduction="none", beta=0.5
    )
    outside = (0.35 + logits[..., 2:4]).clamp_min(0)
    inside = (0.35 - logits[..., 4:]).clamp_min(0)
    return masked_ray_mean(boundary, valid[..., :2]) + 0.5 * (
        masked_ray_mean(outside, valid[..., 2:4])
        + masked_ray_mean(inside, valid[..., 4:])
    )


def sample_photo_ray_thickness(
    maps, cameras, dimensions, image_size, count=48, generator=None
):
    """Sample input rays inside their reference front-to-back interval."""
    origin, forward, directions, photographed = photo_pixel_rays(
        maps, cameras, dimensions, image_size
    )
    first, last, thickness, hit = maps.flatten(-2).unbind(-2)
    span = last - first
    eligible = photographed & (hit > 0.5) & (span > 0.003) & (thickness > 0)
    fraction = (thickness / span.clamp_min(0.003)).clamp(0, 1)
    informative = (fraction < 0.975) | (span < 0.06)
    priority = torch.rand(span.shape, device=span.device, generator=generator)
    priority = (priority + 0.25 * informative).masked_fill(~eligible, -1)
    indices = priority.topk(min(count, span.shape[-1]), dim=-1).indices
    target = fraction.gather(-1, indices)
    valid = eligible.gather(-1, indices)
    beginning = first.gather(-1, indices)
    length = span.gather(-1, indices).masked_fill(~valid, 0)
    stride = (torch.arange(24, device=maps.device, dtype=maps.dtype) + 0.5) / 24
    relative_depth = beginning[..., None] + length[..., None] * stride
    target_depth = ((cameras[..., 4:7].clamp(-0.3, 0.3) - origin) * forward).sum(-1)
    depth = target_depth[..., None, None] + relative_depth
    rays = directions.gather(-2, indices[..., None].expand(-1, -1, -1, 3))
    points = origin[..., None, None, :] + rays[..., None, :] * depth[..., None]
    valid &= points.abs().amax(dim=(-1, -2)) <= 1
    return points, target, valid


def photo_ray_thickness_loss(logits, target, valid):
    """Match the occupied share of the ray, preserving each ray's thickness scale."""
    occupied_fraction = torch.sigmoid(3 * logits).mean(-1)
    error = F.smooth_l1_loss(occupied_fraction, target, beta=0.10, reduction="none")
    return masked_ray_mean(error, valid)


def masked_ray_mean(values, mask):
    numerator = (values * mask).flatten(1).sum(dim=1)
    denominator = mask.flatten(1).sum(dim=1).clamp_min(1)
    return (numerator / denominator).mean()


def background_ray_loss(logits, valid, present):
    return masked_ray_mean(F.softplus(logits), valid & present[..., None, None])


def visible_ray_losses(logits, valid, present):
    mask = valid & present[..., None, None]
    hit = F.smooth_l1_loss(
        -0.02 * logits[..., 0],
        torch.zeros_like(logits[..., 0]),
        beta=0.01,
        reduction="none",
    )
    free = F.softplus(logits[..., 1:])
    hit_mask, free_mask = mask[..., 0], mask[..., 1:]
    return 20 * masked_ray_mean(hit, hit_mask), masked_ray_mean(free, free_mask)
