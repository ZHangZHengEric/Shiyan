"""Causal evidence readout with bounded hierarchical routing for 256K contexts."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


BLOCK = 16
RECENT = 64
GROUP = 16  # fine blocks per 256-token region
REGION_LIMIT = 4
OLD_TOKEN_LIMIT = 512
DENSE_PREFIX = 128


@dataclass
class EvidenceCache:
    keys: Tensor          # [batch, tokens, head_dim], shared across query heads
    values: Tensor
    block_keys: Tensor    # mean key of each completed block, in float32

    group_keys: Tensor | None = None  # mean key of each completed 256-token region


def region_keys(keys):
    b, n, d = keys.shape
    return keys[:, :n // GROUP * GROUP].reshape(b, -1, GROUP, d).mean(2)


def shortlist_regions(scores):
    """Bounded selection; equal boundary scores prefer the earlier region."""
    count = min(REGION_LIMIT, scores.size(-1))
    if count == scores.size(-1):
        return torch.arange(count, device=scores.device).expand_as(scores)
    cutoff = scores.topk(count, sorted=False).values.amin(-1, keepdim=True)
    order = torch.arange(scores.size(-1), device=scores.device)
    # Strict winners outrank cutoff ties, which outrank all other positions.
    priority = (scores > cutoff).int() + (scores >= cutoff).int()
    priority = priority * scores.size(-1) - order.int()
    return priority.topk(count, sorted=False).indices.sort(-1).values


@torch.no_grad()
def select_blocks(query, block_keys, positions, group_keys, mode, p):
    """Return block IDs, inclusion mask and (Top-p) candidate probabilities."""
    device = query.device
    batch = torch.arange(query.size(0), device=device)[:, None, None]
    n_old = (positions + 1 - RECENT + BLOCK - 1) // BLOCK
    with torch.autocast(device_type=device.type, enabled=False):
        q = query.float().mean(2)
        if mode == "top4":
            scores = q @ block_keys.transpose(1, 2)
            scores.masked_fill_(torch.arange(block_keys.size(1), device=device) >= n_old[:, None], -torch.inf)
            selected = scores.argsort(dim=-1, descending=True, stable=True)[..., :4]
            return selected, selected < n_old[None, :, None], None

        # Use only the visible portion of the last eligible region, even when
        # prefill has already built the complete region key for later queries.
        last = (n_old - 1) // GROUP
        within = torch.arange(GROUP, device=device)
        tail = last[:, None] * GROUP + within
        visible = tail < n_old[:, None]
        n_blocks = block_keys.size(1)
        tail_keys = block_keys[:, tail.clamp_max(n_blocks - 1)]
        tail_mean = (tail_keys * visible[None, :, :, None]).sum(2) / visible.sum(1)[:, None]
        coarse = q @ group_keys.transpose(1, 2)
        if n_blocks % GROUP:
            coarse = F.pad(coarse, (0, 1))
        coarse.scatter_(-1, last[None, :, None].expand(q.size(0), -1, 1), (q * tail_mean).sum(-1, keepdim=True))
        coarse.masked_fill_(torch.arange(coarse.size(-1), device=device) > last[:, None], -torch.inf)
        regions = shortlist_regions(coarse)
        blocks = (regions[..., None] * GROUP + within).flatten(2)
        eligible = blocks < n_old[None, :, None]
        blocks = blocks.clamp_max(n_blocks - 1)
        fine = (q.unsqueeze(2) * block_keys[batch, blocks]).sum(-1).masked_fill(~eligible, -torch.inf)
        # Regions are in chronological order. Stable sorting at most 64 fine
        # scores preserves the tie rule without sorting all 16,384 block keys.
        values, rank = fine.sort(dim=-1, descending=True, stable=True)
        probs = values.softmax(-1)
        limit = OLD_TOKEN_LIMIT // BLOCK
        probs = probs[..., :limit]
        selected = blocks.gather(-1, rank[..., :limit])
        before = F.pad(probs.cumsum(-1)[..., :-1], (1, 0))
        keep = values[..., :limit].isfinite()
        if p < 1:
            keep = keep & (before < p)
        return selected, keep, probs


def select_positions(query, block_keys, positions, *, mode="top_p", p=0.9, group_keys=None):
    if mode == "top_p" and group_keys is None:
        group_keys = region_keys(block_keys)
    selected, keep, _ = select_blocks(query, block_keys, positions, group_keys, mode, p)
    if keep.size(0) == keep.size(1) == 1:
        selected = selected[keep].reshape(1, 1, -1)
        keep = torch.ones_like(selected, dtype=torch.bool)
    device = query.device
    recent_start = positions + 1 - RECENT
    old = (selected[..., None] * BLOCK + torch.arange(BLOCK, device=device)).flatten(2)
    valid = keep.repeat_interleave(BLOCK, -1) & (old < recent_start[None, :, None])
    recent = recent_start[:, None] + torch.arange(RECENT, device=device)
    recent = recent.expand(query.size(0), -1, -1)
    return torch.cat((old, recent), dim=-1), torch.cat((valid, torch.ones_like(recent, dtype=torch.bool)), dim=-1)


class EvidenceAttention(nn.Module):
    def __init__(self, width, heads, mode="top_p", p=0.9):
        super().__init__()
        if mode not in ("top_p", "top4") or not 0 < p <= 1:
            raise ValueError("Expected top_p or top4 and 0 < p <= 1")
        self.mode, self.p = mode, p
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
            block_keys = torch.cat((past.block_keys, block_keys), dim=1) if block_keys.size(1) else past.block_keys
        groups = None
        if self.mode == "top_p" and (not full or use_cache):
            if past is None or past.group_keys is None:
                groups = region_keys(block_keys)
            else:
                groups = past.group_keys
                if complete // GROUP > groups.size(1):
                    groups = torch.cat((groups, region_keys(block_keys[:, groups.size(1) * GROUP:])), dim=1)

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
            indices, valid = select_positions(q, block_keys, positions[start:start + 32],
                                              mode=self.mode, p=self.p, group_keys=groups)
            scores = (q @ keys[batch_ids, indices].transpose(-2, -1)) * self.dim**-0.5
            probs = scores.masked_fill(~valid[:, :, None, :], -torch.inf).softmax(-1, dtype=torch.float32)
            outputs.append(probs.to(values.dtype) @ values[batch_ids, indices])
        result = torch.cat(outputs, dim=1).reshape(batch, length, width)
        cache = None
        if use_cache:
            # The initial values view shares storage with the fused K/V projection.
            cache = EvidenceCache(keys, values if past is not None else values.clone(), block_keys, groups)
        return hidden + self.out(result), cache
