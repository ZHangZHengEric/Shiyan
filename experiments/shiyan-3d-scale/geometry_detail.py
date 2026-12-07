"""Local geometry corrections from a finer image-conditioned lattice."""

import torch
from torch import nn


DETAIL_CHANNELS = 8


def pack_detail(grid):
    """Store a 2× denser grid next to a coarse code without mixing its sites."""
    batch, channels, side, _, _ = grid.shape
    half = side // 2
    return (
        grid.reshape(batch, channels, half, 2, half, 2, half, 2)
        .permute(0, 1, 3, 5, 7, 2, 4, 6)
        .reshape(batch, channels * 8, half, half, half)
    )


def unpack_detail(code):
    batch, channels, side, _, _ = code.shape
    return (
        code.reshape(batch, channels // 8, 2, 2, 2, side, side, side)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .reshape(batch, channels // 8, side * 2, side * 2, side * 2)
    )


def detail_decoder():
    # Bias-free layers make a zero detail grid an exact identity correction.
    return nn.Sequential(
        nn.ConvTranspose3d(DETAIL_CHANNELS, 8, 4, stride=2, padding=1, bias=False),
        nn.GELU(),
        nn.ConvTranspose3d(8, 4, 4, stride=2, padding=1, bias=False),
        nn.GELU(),
        nn.ConvTranspose3d(4, 1, 4, stride=2, padding=1, bias=False),
    )


def extend_detail_normalization(normalization, channels=8 * DETAIL_CHANNELS):
    if normalization is None:
        return None
    center, scale = normalization
    if center.ndim < 2 or center.shape[1] != 32:
        return normalization
    extra = (center.shape[0], channels, *center.shape[2:])
    return (
        torch.cat((center, center.new_zeros(extra)), dim=1),
        torch.cat((scale, scale.new_ones(extra)), dim=1),
    )
