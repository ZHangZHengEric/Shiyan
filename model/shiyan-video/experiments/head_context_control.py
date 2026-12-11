"""Parameter-matched global vs 5x5-window attention on the visual readout's 15x17 grid."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, mask):
        b, n, c = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, n, 3, 8, c // 8)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(x)


class ContextRefinement(nn.Module):
    def __init__(self, local, width=512, depth=4):
        super().__init__()
        self.local = local
        self.inp = nn.Linear(128, width)
        self.layers = nn.ModuleList(Layer(width) for _ in range(depth))
        self.out = nn.Linear(width, 128)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        y, x = torch.meshgrid(torch.arange(15), torch.arange(17), indexing="ij")
        points = torch.stack((x.flatten(), y.flatten()), 1)
        relative = (points[:, None] - points[None]).abs().amax(-1)
        self.register_buffer("local_mask", relative <= 2, persistent=False)
        scale = torch.exp(-math.log(10000) * torch.arange(width // 4) / (width // 4))
        xpos = x.flatten()[:, None] * scale
        ypos = y.flatten()[:, None] * scale
        self.register_buffer(
            "position",
            torch.cat((xpos.sin(), xpos.cos(), ypos.sin(), ypos.cos()), 1),
            persistent=False,
        )

    def forward(self, grid):
        b, c, h, w = grid.shape
        if (h, w) != (15, 17):
            raise ValueError("unexpected region feature shape")
        x = self.inp(grid.flatten(2).transpose(1, 2))
        x = x + self.position.to(x.dtype)
        for layer in self.layers:
            x = layer(x, self.local_mask if self.local else None)
        return grid + self.out(x).transpose(1, 2).reshape(b, c, h, w)


def configure(net, mode):
    net.encoder.requires_grad_(False)
    if mode in ("local", "global"):
        net.mix = nn.Sequential(
            net.mix,
            ContextRefinement(mode == "local").to(next(net.parameters()).device),
        )
    elif mode != "base":
        raise ValueError(mode)
    return net
