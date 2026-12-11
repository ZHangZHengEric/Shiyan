"""Assign a fixed total number of visual output directions according to training residual energy."""

import torch
from torch import nn


def directions(cov, rhs, maximum, ridge):
    eye = torch.eye(cov.shape[1], device=cov.device)
    scale = cov.diagonal(dim1=1, dim2=2).mean(1).clamp_min(0.01)
    chol = torch.linalg.cholesky(cov + ridge * scale[:, None, None] * eye)
    whitened = torch.linalg.solve_triangular(chol, rhs, upper=False)
    energy, eig = torch.linalg.eigh(whitened @ whitened.transpose(1, 2))
    chosen = eig[:, :, -maximum:].flip(-1)
    left = torch.linalg.solve_triangular(chol.transpose(1, 2), chosen, upper=True)
    right = chosen.transpose(1, 2) @ whitened
    return energy[:, -maximum:].flip(-1).clamp_min(0), left, right


def allocate(energies, average):
    cells, maximum = energies.shape
    if not 1 <= average <= maximum:
        raise ValueError("mean rank exceeds available directions")
    if maximum == 1:
        return energies.new_ones(cells, dtype=torch.long)
    # Always keep one direction per cell. A stable sort preserves more important
    # directions first inside cells with tied scores.
    pick = (
        energies[:, 1:]
        .flatten()
        .argsort(descending=True, stable=True)[: cells * (average - 1)]
    )
    ranks = torch.bincount(pick // (maximum - 1), minlength=cells) + 1
    assert int(ranks.sum()) == cells * average
    return ranks


def pack(energies, left, right, average):
    ranks = allocate(energies, average)
    used = (
        torch.arange(energies.shape[1], device=energies.device)[None, :]
        < ranks[:, None]
    )
    return dict(
        ranks=ranks,
        left=left.transpose(1, 2)[used].contiguous(),
        right=right[used].contiguous(),
    )


class VariableRankProjection(nn.Module):
    """Batch equal compute sizes at evaluation while storing exactly the retained directions."""

    def __init__(self, packed):
        super().__init__()
        ranks = packed["ranks"].cpu()
        starts = ranks.cumsum(0) - ranks
        self.sizes = []
        maximum = int(ranks.max())
        width = 1
        while width < 2 * maximum:
            ids = torch.where((ranks > width // 2) & (ranks <= width))[0]
            if len(ids):
                self.sizes.append(width)
                valid = torch.arange(width)[None, :] < ranks[ids, None]
                indices = (starts[ids, None] + torch.arange(width)[None, :]).clamp_max(
                    int(ranks.sum()) - 1
                )
                self.register_buffer(f"ids_{width}", ids)
                self.register_buffer(
                    f"left_{width}",
                    (packed["left"][indices] * valid[..., None])
                    .transpose(1, 2)
                    .contiguous(),
                )
                self.register_buffer(
                    f"right_{width}",
                    (packed["right"][indices] * valid[..., None]).contiguous(),
                )
            width *= 2
        self.output_width = packed["right"].shape[-1]

    def forward(self, x):
        result = x.new_empty(len(x), x.shape[1], self.output_width)
        for width in self.sizes:
            ids = getattr(self, f"ids_{width}")
            coeff = x[ids] @ getattr(self, f"left_{width}").float()
            result[ids] = coeff @ getattr(self, f"right_{width}").float()
        return result
