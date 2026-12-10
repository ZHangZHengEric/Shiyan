"""Refine three temporal difference grids using the denoiser's current spatial features."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FrameDeltaRefinement(nn.Module):
    def __init__(self, feature_width: int, frame_channels: int, hidden: int = 32):
        super().__init__()
        delta_width = 3 * frame_channels
        self.motion = nn.Linear(delta_width, hidden, bias=False)
        self.appearance = nn.Linear(feature_width, hidden)
        self.mix = nn.Conv2d(hidden, hidden, 3, padding=1, bias=False)
        self.output = nn.Linear(hidden, delta_width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, delta: Tensor, features: Tensor) -> Tensor:
        motion = self.motion(delta)
        # Multiplicative conditioning keeps zero motion at zero.
        gated = motion * (1 + torch.tanh(self.appearance(features)))
        mixed = self.mix(gated.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return delta + self.output(F.silu(mixed))


def expand_regions(projection: nn.Linear, regional_codes: Tensor, height: int, width: int) -> Tensor:
    """Expand eight row-major regions to the requested grid, preserving portrait order."""
    batch = regional_codes.size(0)
    if height > width:
        regional_codes = regional_codes.reshape(batch, 4, 2, -1).transpose(1, 2).reshape(batch, 8, -1)
    tiles = projection(regional_codes).reshape(batch, 2, 4, 9, 8, -1)
    grid = tiles.permute(0, 1, 3, 2, 4, 5).reshape(batch, 18, 32, -1)
    if height > width:
        grid = grid.transpose(1, 2)
    if grid.shape[1:3] != (height, width):
        grid = F.interpolate(grid.permute(0, 3, 1, 2), size=(height, width),
                             mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    return grid


def apply_frame_components(base: Tensor, differences: Tensor, mean: Tensor | None = None) -> Tensor:
    """Add three signed temporal components and an optional shared appearance residual."""
    early, late, halves = differences.unflatten(-1, (3, -1)).unbind(-2)
    changes = torch.stack((-halves - early, -halves + early, halves - late, halves + late), dim=-2)
    frames = base.unflatten(-1, (4, -1)) + changes
    if mean is not None:
        frames = frames + mean.unsqueeze(-2)
    return frames.flatten(-2)
