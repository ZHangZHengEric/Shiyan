"""Token-level evidence attention for Shiyan-2's 2K context."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


BLOCK = 16
RECENT = 64
OLD_BLOCKS = 4
DENSE_PREFIX = RECENT + OLD_BLOCKS * BLOCK


@dataclass
class EvidenceCache:
    keys: Tensor          # [batch, tokens, head_dim], shared across query heads
    values: Tensor
    block_keys: Tensor    # mean key of each completed block, in float32


def select_positions(query: Tensor, block_keys: Tensor, positions: Tensor):
    """Return token indices and their validity for queries past the dense prefix."""
    device = query.device
    recent_start = positions + 1 - RECENT
    starts = torch.arange(block_keys.size(1), device=device) * BLOCK
    # A partially overlapping old block is eligible, but only its older tokens count.
    eligible = (starts < recent_start[:, None]) & (starts + BLOCK <= positions[:, None] + 1)
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        scores = query.float().mean(dim=2) @ block_keys.transpose(1, 2)
        scores = scores.masked_fill(~eligible, -torch.inf)
        # Stable ties prefer earlier blocks, independent of future or cached length.
        selected = scores.argsort(dim=-1, descending=True, stable=True)[..., :OLD_BLOCKS]
    old = (selected[..., None] * BLOCK + torch.arange(BLOCK, device=device)).flatten(2)
    recent = recent_start[:, None] + torch.arange(RECENT, device=device)
    recent = recent.expand(query.size(0), -1, -1)
    return torch.cat((old, recent), dim=-1), torch.cat(
        (old < recent_start[None, :, None], torch.ones_like(recent, dtype=torch.bool)), dim=-1
    )


class EvidenceAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * self.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, hidden, encoded, past, full, use_cache):
        batch, length, width = hidden.shape
        query = self.q_norm(self.q(self.norm(hidden)).reshape(batch, length, self.heads, self.dim))
        keys, values = self.kv(encoded).chunk(2, dim=-1)
        keys = self.k_norm(keys)
        offset = 0 if past is None else past.keys.size(1)
        if past is not None:
            keys = torch.cat((past.keys, keys), dim=1)
            values = torch.cat((past.values, values), dim=1)
        end = offset + length
        complete = end // BLOCK
        new_blocks = keys[:, offset // BLOCK * BLOCK : complete * BLOCK]
        block_keys = new_blocks.detach().float().reshape(batch, -1, BLOCK, self.dim).mean(dim=2)
        if past is not None:
            block_keys = torch.cat((past.block_keys, block_keys), dim=1)

        positions = torch.arange(offset, end, device=hidden.device)
        dense = length if full else max(0, min(end, DENSE_PREFIX) - offset)
        outputs = []
        if dense:
            stop = offset + dense
            allowed = torch.arange(stop, device=hidden.device) <= positions[:dense, None]
            attended = F.scaled_dot_product_attention(
                query[:, :dense].transpose(1, 2), keys[:, None, :stop], values[:, None, :stop],
                attn_mask=allowed,
            )
            outputs.append(attended.transpose(1, 2))
        # Bound temporary gather size; only selected K/V enter fine-grained attention.
        batch_ids = torch.arange(batch, device=hidden.device)[:, None, None]
        for start in range(dense, length, 32):
            q = query[:, start:start + 32]
            indices, valid = select_positions(q, block_keys, positions[start:start + 32])
            scores = (q @ keys[batch_ids, indices].transpose(-2, -1)) * self.dim**-0.5
            probs = scores.masked_fill(~valid[:, :, None, :], -torch.inf).softmax(-1, dtype=torch.float32)
            outputs.append(probs.to(values.dtype) @ values[batch_ids, indices])
        result = torch.cat(outputs, dim=1).reshape(batch, length, width)
        cache = None
        if use_cache:
            # The initial values view shares storage with the fused K/V projection.
            cache = EvidenceCache(keys, values if past is not None else values.clone(), block_keys)
        return hidden + self.out(result), cache
