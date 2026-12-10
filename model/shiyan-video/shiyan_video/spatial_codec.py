"""A four-frame codec with independently reconstructed frames and an orthonormal basis."""

import torch
from torch import nn
from torch.nn import functional as F


class FrameSpatialCodec(nn.Module):
    stride = 16
    frame_width = 256

    def __init__(self, basis):
        super().__init__()
        if basis.shape != (256, 3, 16, 16) or not basis.isfinite().all():
            raise ValueError("expected a finite 256 by 3 by 16 by 16 frame basis")
        matrix = basis.float().reshape(256, -1)
        identity = torch.eye(256, device=basis.device)
        if not torch.allclose(matrix @ matrix.T, identity, atol=2e-5, rtol=1e-4):
            raise ValueError("frame basis must have orthonormal rows")
        self.register_buffer("basis", basis.float().clone())

    def encode_blocks(self, frames, state=None):
        batch, count, _, h, w = frames.shape
        if not count or count % 4:
            raise ValueError("frame sequence must contain complete four-frame blocks")
        flat = frames.flatten(0, 1)
        if w % 16 or h % 16:
            flat = F.pad(flat, (0, -w % 16, 0, -h % 16), mode="replicate")
        z = F.conv2d(flat - 0.5, self.basis, stride=16)
        return z.reshape(batch, count // 4, 4 * 256, *z.shape[-2:]).permute(
            0, 1, 3, 4, 2
        ), None

    def decoder_state_from_tail(self, latent):
        return latent.new_empty((len(latent), 0))

    def decode_blocks(self, latents, state=None):
        b, n, h, w, c = latents.shape
        z = latents.permute(0, 1, 4, 2, 3).reshape(b * n * 4, 256, h, w)
        rgb = F.conv_transpose2d(z, self.basis, stride=16) + 0.5
        return rgb.reshape(b, n * 4, 3, *rgb.shape[-2:]), None
