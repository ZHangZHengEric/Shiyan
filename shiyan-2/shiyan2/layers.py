"""Shared feed-forward and rotary position operations."""

import torch
from torch import nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        value, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(value * F.silu(gate))


def rope_angles(positions, dim):
    frequency = 10000.0 ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    phase = (positions.float()[:, None] * frequency).repeat(1, 2)
    return phase.cos(), phase.sin()


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-right, left), dim=-1) * sin.to(x.dtype)
