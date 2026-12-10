"""Trainable 2048-dimensional regional bottleneck and frozen overlap decoder for reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F


class AppearanceMotionProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(256, 128)
        self.d = nn.Linear(768, 128, bias=False)

    def forward(self, x):
        frames = x.float().unflatten(-1, (4, 256))
        p, q, r, s = frames.unbind(-2)
        motion = torch.cat(((q - p) / 2, (s - r) / 2, ((s + r) - (q + p)) / 4), dim=-1)
        return torch.cat((self.a(frames.mean(-2)), self.d(motion)), dim=-1)


class SeparateNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(1024), nn.LayerNorm(1024, bias=False)])

    def forward(self, x):
        a, d = x.unflatten(-1, (8, 256)).chunk(2, -1)
        return torch.cat(
            [n(v.reshape(-1, 1024)).unflatten(-1, (8, 128)) for n, v in zip(self.norms, (a, d))], dim=-1
        ).flatten(1)


class RegionalFC2048(nn.Module):
    """Keep the original channel projection and add a regional grouped dense map."""

    def __init__(self):
        super().__init__()
        self.projection = AppearanceMotionProjection()
        self.norm = SeparateNorm()
        y, x = torch.meshgrid(torch.linspace(-1, 1, 9), torch.linspace(-1, 1, 8), indexing="ij")
        signs = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        factors = torch.stack([(1 + 0.25 * (sy * y + sx * x)) / 72 for sy, sx in signs])
        # Start near the control's output scale. The diagonal initialization
        # does not constrain which source channels or locations a unit learns.
        weight = torch.eye(64)[None, :, :, None, None] * factors[:, None, None]
        self.regional_weight = nn.Parameter(weight)

    def _weights_for(self, height, width, portrait):
        weight = self.regional_weight
        if portrait:
            weight = weight.transpose(-1, -2)
        old_h, old_w = weight.shape[-2:]
        if (height, width) != (old_h, old_w):
            shape = (*weight.shape[:-2], height, width)
            # Adjust the learned weights to the input geometry. The input grid
            # itself is neither averaged nor resized.
            weight = F.interpolate(
                weight.reshape(-1, 1, old_h, old_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(shape)
            weight = weight * (old_h * old_w) / (height * width)
        return weight

    def forward(self, grid):
        batch, height, width, _ = grid.shape
        portrait = height > width
        rows, cols = (4, 2) if portrait else (2, 4)
        features = self.projection(grid).reshape(batch, height, width, 4, 64)
        if height % rows == 0 and width % cols == 0:
            tile_h, tile_w = height // rows, width // cols
            tiles = features.reshape(batch, rows, tile_h, cols, tile_w, 4, 64)
            tiles = tiles.permute(0, 1, 3, 5, 6, 2, 4).flatten(1, 2)
            compressed = torch.einsum(
                "brkihw,kdihw->brkd", tiles, self._weights_for(tile_h, tile_w, portrait)
            )
            return self.norm(compressed.flatten(1))

        regions = []
        weights = {}
        for row in range(rows):
            y0, y1 = row * height // rows, ((row + 1) * height + rows - 1) // rows
            for col in range(cols):
                x0, x1 = col * width // cols, ((col + 1) * width + cols - 1) // cols
                shape = (y1 - y0, x1 - x0)
                if shape not in weights:
                    weights[shape] = self._weights_for(*shape, portrait)
                tile = features[:, y0:y1, x0:x1]
                regions.append(torch.einsum("bhwki,kdihw->bkd", tile, weights[shape]))
        return self.norm(torch.stack(regions, dim=1).flatten(1))


class OverlapRepair(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.grid_detail = None
        self.neighbors = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 24, 3, padding=1), nn.SiLU()
        )
        self.overlap = nn.ConvTranspose2d(24, 8, 32, stride=16, padding=8)
        self.combine = nn.Sequential(
            nn.Conv2d(13, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        nn.init.zeros_(self.combine[-1].weight)
        nn.init.zeros_(self.combine[-1].bias)

    def forward(self, latent, rgb):
        detail = self.overlap(self.neighbors(latent.float()))
        height, width = rgb.shape[-2:]
        y = torch.arange(height, device=rgb.device)
        x = torch.arange(width, device=rgb.device)
        horizontal = ((y % 16 == 0) | (y % 16 == 15))[None, None, :, None].expand(len(rgb), 1, height, width)
        vertical = ((x % 16 == 0) | (x % 16 == 15))[None, None, None, :].expand(len(rgb), 1, height, width)
        features = torch.cat((rgb.float(), detail.float(), horizontal.float(), vertical.float()), dim=1)
        result = rgb.float() + self.combine(features)
        if self.grid_detail is not None:
            result = result + self.grid_detail(latent)
        return result


def temporal_l1(prediction, target, prev_prediction=None, prev_target=None):
    if prev_prediction is not None:
        prediction = torch.cat((prev_prediction[None], prediction), dim=0)
        target = torch.cat((prev_target[None], target), dim=0)
    target_change = target.diff(dim=0)
    error = (prediction.diff(dim=0) - target_change).abs().mean(dim=1)
    activity = target_change.abs().mean(dim=1)
    scale = activity.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
    # Give every pixel a base weight and emphasize larger observed changes
    # continuously. No motion classification or region mask is needed.
    importance = 0.5 + 0.5 * activity / scale
    return (error * importance).sum() / importance.sum()
