"""Candidate for the four-frame reconstruction head; the production CNN remains intact."""

import torch
from torch import nn
from torch.nn import functional as F


class SpaceTimeResidual(nn.Module):
    def __init__(self, width=1536, depth=7):
        super().__init__()
        self.frame_in = nn.Linear(256, width)
        self.context_in = nn.Linear(640, width)
        self.frame_position = nn.Parameter(torch.randn(4, width) * 0.01)
        self.coordinates = nn.Linear(3, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                16,
                4 * width,
                0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        )
        self.fine = nn.Linear(256, 128)
        self.detail = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        self.out = nn.Conv2d(128, 256, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, context, time):
        b, h, w, _ = state.shape
        gh, gw = (8, 6) if h > w else (6, 8)
        frames = (
            state.reshape(b, h, w, 4, 256)
            .permute(0, 3, 4, 1, 2)
            .reshape(b * 4, 256, h, w)
        )
        coarse = F.adaptive_avg_pool2d(frames, (gh, gw)).permute(0, 2, 3, 1)
        cond = F.adaptive_avg_pool2d(context.permute(0, 3, 1, 2), (gh, gw)).permute(
            0, 2, 3, 1
        )
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, gh, device=state.device),
            torch.linspace(-1, 1, gw, device=state.device),
            indexing="ij",
        )
        loc = torch.stack(
            (
                y.expand(b, -1, -1),
                x.expand(b, -1, -1),
                time[:, None, None].expand(-1, gh, gw),
            ),
            dim=-1,
        )
        tokens = (
            self.frame_in(coarse).reshape(b, 4, gh, gw, -1)
            + (self.context_in(cond) + self.coordinates(loc))[:, None]
            + self.frame_position[None, :, None, None]
        )
        tokens = tokens.flatten(1, 3)
        for layer in self.layers:
            tokens = layer(tokens)
        delta = self.detail(tokens).reshape(b * 4, gh, gw, 128).permute(0, 3, 1, 2)
        fine = self.fine(frames.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        delta = self.out(
            F.silu(
                fine
                + F.interpolate(delta, (h, w), mode="bilinear", align_corners=False)
            )
        )
        return (
            delta.reshape(b, 4, 256, h, w).permute(0, 3, 4, 1, 2).reshape(b, h, w, 1024)
        )


def attach(flow):
    flow.space_time = SpaceTimeResidual().to(next(flow.parameters()).device)

    def add_residual(module, args, output):
        context, state, t = args[:3]
        return output + module.space_time(state, context, t)

    flow.register_forward_hook(add_residual)
