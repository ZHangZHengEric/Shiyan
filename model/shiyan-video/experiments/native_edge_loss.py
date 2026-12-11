"""Supervise patch contrast and signed patch seams before the fixed display refinement."""

import numpy as np
import torch
from torch.nn import functional as F


class NativeEdges:
    def __init__(self, basis):
        gray = (
            basis * basis.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
        ).sum(1)
        self.filters = torch.cat(
            (gray.diff(dim=1).flatten(1), gray.diff(dim=2).flatten(1)), 1
        ).T.contiguous()
        self.borders = [
            (gray[:, :, 0].T.contiguous(), gray[:, :, -1].T.contiguous()),
            (gray[:, 0, :].T.contiguous(), gray[:, -1, :].T.contiguous()),
        ]

    def loss(self, predicted, target, positions, filters):
        x = predicted.unflatten(-1, (4, 256))
        y = target.unflatten(-1, (4, 256))
        sampled = self.filters[filters]

        def contrast(z):
            return (F.linear(z, sampled).float().square().mean(-1) + 1e-6).sqrt()

        texture = (contrast(x) - contrast(y)).abs().mean()
        residual = x - y
        seam_sum, count = 0.0, 0
        for offset, (begin, end) in zip((1, 64), self.borders):
            valid = (
                positions % 64 != 63
                if offset == 1
                else np.ones_like(positions, dtype=bool)
            )
            left = np.flatnonzero(valid & np.isin(positions + offset, positions))
            if len(left):
                right = np.searchsorted(positions, positions[left] + offset)
                a = torch.as_tensor(left, device=x.device)
                b = torch.as_tensor(right, device=x.device)
                jump = (
                    F.linear(residual[b], begin).float()
                    - F.linear(residual[a], end).float()
                )
                seam_sum = seam_sum + jump.abs().sum()
                count += jump.numel()
        seam = seam_sum / count if count else texture.new_zeros(())
        return texture, seam
