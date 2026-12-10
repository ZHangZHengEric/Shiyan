"""Space-time conditioning for four-frame reconstruction and latent-to-RGB refinement."""

import torch
from torch import nn
from torch.nn import functional as F


class MotionCondition(nn.Module):
    """Build a per-frame condition once, then reuse it on every flow evaluation."""

    def __init__(self, basis, width=1408, layers=12, context_channels=640):
        super().__init__()
        self.register_buffer("basis", basis.detach().clone(), persistent=False)
        self.history = nn.Linear(context_channels, width)
        self.regions = nn.Linear(256, width)
        self.frame = nn.Parameter(torch.randn(4, width) * 0.02)
        self.xy = nn.Linear(2, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                16,
                4 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        self.to_patch = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * 4 * 96))
        self.local = nn.Conv2d(context_channels, 96, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1), nn.SiLU(), nn.Conv2d(96, 96, 3, padding=1)
        )
        self.detail = nn.Conv2d(96, 256, 1)
        self.displacement = nn.Conv2d(96, 2, 3, padding=1)
        nn.init.normal_(self.detail.weight, std=0.0003)
        nn.init.zeros_(self.detail.bias)
        nn.init.zeros_(self.displacement.weight)
        nn.init.zeros_(self.displacement.bias)

    def forward(self, hidden, context, previous):
        batch, height, width, _ = context.shape
        portrait = height > width
        rows, cols = (8, 6) if portrait else (6, 8)
        ry, rx = (4, 2) if portrait else (2, 4)
        coarse = F.adaptive_avg_pool2d(context.permute(0, 3, 1, 2), (rows, cols))
        regions = (
            self.regions(hidden.reshape(batch, 8, 256))
            .transpose(1, 2)
            .reshape(batch, -1, ry, rx)
        )
        regions = F.interpolate(regions, (rows, cols), mode="nearest").permute(
            0, 2, 3, 1
        )
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, rows, device=hidden.device),
            torch.linspace(-1, 1, cols, device=hidden.device),
            indexing="ij",
        )
        tokens = (
            self.history(coarse.permute(0, 2, 3, 1))
            + regions
            + self.xy(torch.stack((y, x), -1))
        )
        tokens = (tokens[:, None] + self.frame[None, :, None, None].to(tokens)).flatten(
            1, 3
        )
        for layer in self.layers:
            tokens = layer(tokens)
        patches = (
            self.to_patch(tokens).reshape(batch * 4, rows, cols, -1).permute(0, 3, 1, 2)
        )
        fine = F.interpolate(
            F.pixel_shuffle(patches, 4),
            (height, width),
            mode="bilinear",
            align_corners=False,
        )
        fine = (
            fine.unflatten(0, (batch, 4))
            + self.local(context.permute(0, 3, 1, 2))[:, None]
        )
        fine = fine.flatten(0, 1)
        fine = fine + self.refine(fine)
        delta = self.detail(fine)
        if previous is not None:
            # The last available frame can move to a different position in each new frame.
            anchor = previous[..., -256:].permute(0, 3, 1, 2).float()
            stride = self.basis.shape[-1]
            image = F.conv_transpose2d(anchor, self.basis, stride=stride).float()
            ih, iw = image.shape[-2:]
            sy, sx = torch.meshgrid(
                torch.arange(ih, device=hidden.device, dtype=torch.float32),
                torch.arange(iw, device=hidden.device, dtype=torch.float32),
                indexing="ij",
            )
            xy = torch.stack((sx, sy), -1)
            offsets = 6 * stride * self.displacement(fine).float().tanh()
            offsets = F.interpolate(
                offsets, (ih, iw), mode="bilinear", align_corners=False
            )
            coords = (
                2 * (xy + offsets.permute(0, 2, 3, 1) + 0.5) / xy.new_tensor((iw, ih))
                - 1
            )
            tracks = image.repeat_interleave(4, dim=0)
            shifted = F.grid_sample(
                tracks, coords, padding_mode="border", align_corners=False
            )
            delta = delta + F.conv2d(shifted - tracks, self.basis, stride=stride).to(
                delta
            )
        return delta.reshape(batch, 4 * 256, height, width).permute(0, 2, 3, 1)


class GridDetailDecoder(nn.Module):
    """Decode a learned RGB detail residual from each encoded frame's spatial grid."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 32 * 16, 1),
            nn.PixelShuffle(4),
            nn.SiLU(),
            nn.Conv2d(32, 3 * 16, 3, padding=1),
            nn.PixelShuffle(4),
        )
        nn.init.zeros_(self.features[-2].weight)
        nn.init.zeros_(self.features[-2].bias)

    def forward(self, grid):
        return self.features(grid)
