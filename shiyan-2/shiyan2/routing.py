"""Causal 256-token region and 16-token block routing, without sorting or a read cap."""
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor
import torch.nn.functional as F

BLOCK = 16
GROUP = 16
WINDOW = 64
QUERY_TILE = 32


@dataclass
class LayerMemory:
    keys: Tensor           # RoPE token K; V and all summaries are position-independent
    values: Tensor
    unfinished_keys: Tensor  # unrotated token K since the most recent block boundary
    block_keys: Tensor
    block_values: Tensor
    region_keys: Tensor
    region_values: Tensor


def append(old, new):
    if old is None or not old.size(1):
        return new
    return torch.cat((old, new), 1) if new.size(1) else old


def pool(x, group):
    b, n, d = x.shape
    return x[:, :n // group * group].reshape(b, n // group, group, d).mean(2)


def extend_memory(past, content_keys, token_keys, values):
    raw = append(past.unfinished_keys if past else None, content_keys)
    keys = append(past.keys if past else None, token_keys)
    values = append(past.values if past else None, values)
    block_k = append(past.block_keys if past else None, pool(raw, BLOCK))
    block_v = append(past.block_values if past else None, pool(values[:, values.size(1)-raw.size(1):], BLOCK))
    first_new_region = 0 if past is None else past.region_keys.size(1)
    region_k = append(past.region_keys if past else None, pool(block_k[:, first_new_region * GROUP:], GROUP))
    region_v = append(past.region_values if past else None, pool(block_v[:, first_new_region * GROUP:], GROUP))
    tail = raw[:, raw.size(1) // BLOCK * BLOCK:].clone()
    # The first V may otherwise keep the complete fused QKV projection alive.
    return LayerMemory(keys, values if past is not None and past.values.size(1) else values.clone(),
                       tail, block_k, block_v, region_k, region_v)


def region_attention(q, memory, old_blocks, complete_limit):
    """Attention over complete old regions and one query-specific partial region."""
    # The final (partial) region is formed only from eligible completed blocks.
    full_count = old_blocks // GROUP
    partial = old_blocks % GROUP
    slots = torch.arange(GROUP, device=q.device)
    ids = (full_count[:, None] * GROUP + slots).clamp_max(memory.block_keys.size(1) - 1)
    weights = (slots < partial[:, None]).to(q.dtype) / partial[:, None].clamp_min(1)
    tail_k = (weights[None, :, :, None] * memory.block_keys[:, ids].float()).sum(2)
    tail_v = (weights[None, :, :, None] * memory.block_values[:, ids].float()).sum(2)
    scale = sqrt(q.size(-1))
    scores = (q @ F.normalize(memory.region_keys[:, :complete_limit].float(), dim=-1).transpose(1, 2)) * scale
    tail_score = (q * F.normalize(tail_k, dim=-1)).sum(-1, keepdim=True) * scale
    scores = torch.cat((scores, tail_score), -1)
    complete = torch.arange(complete_limit, device=q.device) < full_count[:, None]
    visible = torch.cat((complete, partial[:, None] > 0), -1)
    masked = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
    probs = masked.softmax(-1) * visible
    context = probs[..., :-1] @ memory.region_values[:, :complete_limit].float() + probs[..., -1:] * tail_v
    return context, scores, visible, full_count


def opened_blocks(q, memory, old_blocks, scores, visible, full_count, bias):
    """Both binary decisions use learned logits. No sibling competition or quota."""
    opened = visible & (scores + bias[0] > 0)
    batch, row, slot = opened.nonzero(as_tuple=True)
    region = torch.where(slot == scores.size(-1) - 1, full_count[row], slot)
    block = region[:, None] * GROUP + torch.arange(GROUP, device=q.device)
    parent, child = (block < old_blocks[row, None]).nonzero(as_tuple=True)
    batch, row, block = batch[parent], row[parent], block[parent, child]
    fine_k = F.normalize(memory.block_keys[batch, block].float(), dim=-1)
    scores = (q[batch, row] * fine_k).sum(-1) * sqrt(q.size(-1))
    passed = scores + bias[1] > 0
    return batch[passed], row[passed], block[passed]


def soft_attention(content_q, token_q, memory, positions, bias, temperature, cost_mask):
    """Dense causal token attention with differentiable coarse and fine log gates."""
    outputs = []
    cost = bias.float().sum() * 0
    keys = F.normalize(memory.block_keys.float(), dim=-1)
    offset = memory.keys.size(1) - positions.numel()
    for start in range(0, positions.numel(), QUERY_TILE):
        pos = positions[start:start + QUERY_TILE]
        q = token_q[:, start:start + pos.numel()].transpose(1, 2)
        stop = offset + start + pos.numel()
        token = torch.arange(stop, device=q.device)
        causal = token <= pos[:, None]
        context = 0
        log_weight = torch.zeros_like(causal, dtype=torch.float32)
        if stop > WINDOW:
            old_end = (pos + 1 - WINDOW).clamp_min(0)
            old_blocks = (old_end + BLOCK - 1) // BLOCK
            n = (stop - WINDOW + BLOCK - 1) // BLOCK
            block = torch.arange(n, device=q.device)
            with torch.autocast(device_type=q.device.type, enabled=False):
                query = F.normalize(content_q[:, start:start + pos.numel()].float().mean(2), dim=-1)
                summary, coarse, _, complete = region_attention(query, memory, old_blocks, n // GROUP)
                context = summary[:, None].to(q.dtype)
                # The last score represents this query's partially eligible region.
                slot = torch.where(block // GROUP < complete[:, None], block // GROUP, coarse.size(-1)-1)
                coarse = coarse.gather(-1, slot.expand(query.size(0), -1, -1))
                fine = (query @ keys[:, :n].transpose(1, 2)) * sqrt(query.size(-1))
                parent = F.logsigmoid((coarse + bias[0]) / temperature)
                joint = parent + F.logsigmoid((fine + bias[1]) / temperature)
                log_weight = torch.where(token < old_end[:, None], joint[:, :, (token // BLOCK).clamp_max(n-1)], 0.)
                if cost_mask is not None:
                    # Expected fine-key comparisons plus expected old token reads.
                    span = (old_end[:, None] - block * BLOCK).clamp(0, BLOCK)
                    work = parent.exp() * (span > 0) + joint.exp() * span
                    cost = cost + (work.sum(-1) * cost_mask[:, start:start + pos.numel()]).sum()
        scores = q @ memory.keys[:, None, :stop].transpose(-2, -1) * q.size(-1)**-0.5
        logits = (scores.float() + log_weight.reshape(-1, 1, pos.numel(), stop)).masked_fill(~causal, -torch.inf)
        probs = logits.softmax(-1).to(memory.values.dtype)
        outputs.append(((probs @ memory.values[:, None, :stop]) + context).transpose(1, 2))
    return torch.cat(outputs, 1), cost


def token_attention(q, memory, positions, selected):
    """Pad only to the tile's largest selection. Gather before computing token scores."""
    batch_size, length, _, dim = q.shape
    recent = positions[:, None] - torch.arange(WINDOW-1, -1, -1, device=q.device)
    indices = recent.clamp_min(0).expand(batch_size, -1, -1)
    valid = (recent >= 0).expand_as(indices)
    if selected is not None and selected[0].numel():
        batch, row, block = selected
        # nonzero enumerates parents in row-major order. Fine filtering preserves it.
        owner = batch * length + row
        counts = torch.bincount(owner, minlength=batch_size * length)
        start = counts.cumsum(0) - counts
        packed = block.new_full((batch_size * length, int(counts.max())), -1)
        packed[owner, torch.arange(block.numel(), device=q.device) - start[owner]] = block
        old = (packed.reshape(batch_size, length, -1, 1) * BLOCK + torch.arange(BLOCK, device=q.device)).flatten(2)
        keep = (old >= 0) & (old < recent[:, :1])
        indices = torch.cat((indices, old.clamp_min(0)), -1)
        valid = torch.cat((valid, keep), -1)
    batch_ids = torch.arange(batch_size, device=q.device)[:, None, None]
    scores = (q @ memory.keys[batch_ids, indices].transpose(-1, -2)) * dim**-0.5
    probs = scores.masked_fill(~valid[:, :, None, :], -torch.inf).softmax(-1, dtype=torch.float32)
    return probs.to(memory.values.dtype) @ memory.values[batch_ids, indices]


def hierarchical_attention(content_q, token_q, memory, positions, bias, full, trace=None, random_counts=None, generator=None):
    result = []
    for start in range(0, positions.numel(), QUERY_TILE):
        pos = positions[start:start + QUERY_TILE]
        q = token_q[:, start:start + QUERY_TILE]
        context, selected = 0, None
        # With up to WINDOW tokens there is no old history in this slice.
        stop = memory.keys.size(1) - positions.numel() + start + pos.numel()
        if stop > WINDOW:
            old = ((pos + 1 - WINDOW + BLOCK - 1) // BLOCK).clamp_min(0)
            with torch.autocast(device_type=q.device.type, enabled=False):
                route_q = F.normalize(content_q[:, start:start + QUERY_TILE].float().mean(2), dim=-1)
                complete_limit = ((stop - WINDOW + BLOCK - 1) // BLOCK) // GROUP
                summary, scores, visible, full_count = region_attention(route_q, memory, old, complete_limit)
                context = summary[:, :, None, :].to(q.dtype)
                if random_counts is not None:
                    counts = random_counts[:, start:start + pos.numel()]
                    n = (stop - WINDOW + BLOCK - 1) // BLOCK
                    noise = torch.rand((*counts.shape, n), device=q.device, generator=generator)
                    rank = noise.masked_fill(torch.arange(n, device=q.device) >= old[:, None], 2.).argsort(-1)
                    batch, row, slot = (torch.arange(n, device=q.device) < counts[..., None]).nonzero(as_tuple=True)
                    selected = batch, row, rank[batch, row, slot]
                elif not full:
                    selected = opened_blocks(route_q, memory, old, scores, visible, full_count, bias)
                if trace is not None:
                    batch, row, block = selected
                    trace.append(torch.stack((batch, pos[row], block), dim=1))
        if full or stop <= WINDOW:
            allowed = torch.arange(stop, device=q.device) <= pos[:, None]
            exact = F.scaled_dot_product_attention(q.transpose(1, 2), memory.keys[:, None, :stop],
                                                   memory.values[:, None, :stop], attn_mask=allowed).transpose(1, 2)
        else:
            exact = token_attention(q, memory, pos, selected)
        result.append(exact + context)
    return torch.cat(result, 1)
