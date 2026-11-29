"""Causal language model with sliding-window attention, global block attention and sparse readout."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .layers import SwiGLU, rope_angles, rotate
from .readout import BLOCK, EvidenceAttention, EvidenceCache


@dataclass(frozen=True)
class Shiyan2Config:
    vocab_size: int = 16384
    width: int = 512
    local_ffn: int = 1152
    global_ffn: int = 1760
    context_length: int = 2048
    readout_mode: str = "top_p"
    readout_p: float = 0.9

    def __post_init__(self):
        if min(self.vocab_size, self.width, self.local_ffn, self.global_ffn, self.context_length) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.width % 16:
            raise ValueError("Eight query heads with RoPE require width divisible by 16")


@dataclass
class UnitCache:
    local: tuple[Tensor, Tensor]
    block: tuple[Tensor, Tensor] | None
    context: Tensor


@dataclass
class Shiyan2Cache:
    units: tuple[UnitCache, ...]
    evidence: EvidenceCache


@dataclass
class Shiyan2Output:
    logits: Tensor
    loss: Tensor | None
    cache: Shiyan2Cache | None


LOCAL_WINDOW = 64


def window_attention(q, k, v):
    """Tiled causal SDPA. Each query sees itself and up to 63 previous tokens."""
    length = q.size(2)
    history = k.size(2) - length
    outputs = []
    for start in range(0, length, LOCAL_WINDOW):
        stop = min(start + LOCAL_WINDOW, length)
        left = max(0, history + start + 1 - LOCAL_WINDOW)
        right = history + stop
        q_pos = torch.arange(history + start, right, device=q.device)
        k_pos = torch.arange(left, right, device=q.device)
        distance = q_pos[:, None] - k_pos
        allowed = (distance >= 0) & (distance < LOCAL_WINDOW)
        outputs.append(F.scaled_dot_product_attention(
            q[:, :, start:stop], k[:, :, left:right], v[:, :, left:right], attn_mask=allowed
        ))
    return torch.cat(outputs, dim=2) if len(outputs) > 1 else outputs[0]


class AttentionLayer(nn.Module):
    """Pre-norm GQA and SwiGLU, used on token positions or completed blocks."""
    def __init__(self, cfg, *, kv_heads, intermediate):
        super().__init__()
        self.dim = cfg.width // 8
        self.kv_heads = kv_heads
        self.norm = nn.RMSNorm(cfg.width, eps=1e-6)
        self.qkv = nn.Linear(cfg.width, (8 + 2 * kv_heads) * self.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ffn_norm = nn.RMSNorm(cfg.width, eps=1e-6)
        self.ffn = SwiGLU(cfg.width, intermediate)

    def forward(self, x, past, angles, block_mask=None):
        b, n, width = x.shape
        projected = self.qkv(self.norm(x)).reshape(b, n, -1, self.dim).transpose(1, 2)
        q, k, v = projected.split((8, self.kv_heads, self.kv_heads), dim=1)
        q = rotate(self.q_norm(q), *angles)
        k = rotate(self.k_norm(k), *angles)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        group = 8 // self.kv_heads
        keys = k.repeat_interleave(group, dim=1)
        values = v.repeat_interleave(group, dim=1)
        if block_mask is None:
            mixed = window_attention(q, keys, values)
        else:
            mixed = F.scaled_dot_product_attention(q, keys, values, attn_mask=block_mask)
        x = x + self.out(mixed.transpose(1, 2).reshape(b, n, width))
        return x + self.ffn(self.ffn_norm(x)), (k, v)


@dataclass
class BlockSchedule:
    """Positions shared by the six units; each unit computes its own summaries."""
    start: int
    angles: tuple[Tensor, Tensor]
    mask: Tensor
    slots: Tensor


def block_schedule(offset, length, dim, device):
    start = BLOCK - 1 - offset % BLOCK
    if start >= length:
        return None
    first, stop = offset // BLOCK, (offset + length) // BLOCK
    ids = torch.arange(first, stop, device=device)
    mask = torch.arange(stop, device=device) <= ids[:, None]
    slots = (torch.arange(length, device=device) + offset % BLOCK + 1) // BLOCK
    return BlockSchedule(start, rope_angles(ids, dim), mask, slots)


class Shiyan2Unit(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.local = AttentionLayer(cfg, kv_heads=4, intermediate=cfg.local_ffn)
        self.block = AttentionLayer(cfg, kv_heads=2, intermediate=cfg.global_ffn)

    def forward(self, x, past, angles, schedule, use_cache):
        local, kv = self.local(x, past.local if past else None, angles)
        previous = past.context if past else local.new_zeros(local.size(0), 1, local.size(2))
        block_kv = past.block if past else None
        latest = previous
        if schedule is None:
            hidden = local + previous
        else:
            # A block consumes this unit's local output at the visible block end.
            summaries, block_kv = self.block(local[:, schedule.start::BLOCK], block_kv,
                                             schedule.angles, block_mask=schedule.mask)
            contexts = torch.cat((previous, summaries), dim=1)
            hidden = local + contexts.index_select(1, schedule.slots)
            if use_cache:
                latest = summaries[:, -1:].clone()
                if past is None or past.block is None:
                    # The first V is a view into the fused QKV projection.
                    block_kv = (block_kv[0], block_kv[1].clone())
        cache = None
        if use_cache:
            tails = tuple(t[:, :, -(LOCAL_WINDOW - 1):].clone() for t in kv)
            cache = UnitCache(tails, block_kv, latest)
        return hidden, local, cache


class Shiyan2ForCausalLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or Shiyan2Config()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.units = nn.ModuleList(Shiyan2Unit(cfg) for _ in range(6))
        self.readout = EvidenceAttention(cfg.width, heads=8, mode=cfg.readout_mode, p=cfg.readout_p)
        self.final_norm = nn.RMSNorm(cfg.width, eps=1e-6)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids, labels=None, *, past=None, use_cache=False, full_readout=False):
        """Process new unpadded token IDs. Logits at i predict the token at i+1."""
        offset = 0 if past is None else past.evidence.keys.size(1)
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.context_length - offset:
            raise ValueError("Expected [batch, new_tokens] within the context limit")
        if labels is not None and (past is not None or labels.shape != input_ids.shape):
            raise ValueError("Training requires full sequences and labels shaped like input_ids")
        if past is not None and past.evidence.keys.size(0) != input_ids.size(0):
            raise ValueError("Cached and new inputs must have the same batch size")
        positions = torch.arange(offset, offset + input_ids.size(1), device=input_ids.device)
        angles = rope_angles(positions, self.config.width // 8)
        schedule = block_schedule(offset, input_ids.size(1), self.config.width // 8, input_ids.device)
        hidden = self.embedding(input_ids)
        unit_caches = []
        for i, unit in enumerate(self.units):
            hidden, local, cache = unit(hidden, past.units[i] if past else None, angles, schedule, use_cache)
            if i == 0:
                evidence_source = local
            if use_cache:
                unit_caches.append(cache)
        hidden, evidence = self.readout(hidden, evidence_source, past.evidence if past else None,
                                        full_readout, use_cache)
        logits = F.linear(self.final_norm(hidden), self.embedding.weight)
        loss = None
        if labels is not None:
            targets = labels[:, 1:].reshape(-1)
            predictions = logits[:, :-1].reshape(-1, logits.size(-1)).float()
            total = F.cross_entropy(predictions, targets, ignore_index=-100, reduction="sum")
            loss = total / (targets != -100).sum().clamp_min(1)
        cache = Shiyan2Cache(tuple(unit_caches), evidence) if use_cache else None
        return Shiyan2Output(logits, loss, cache)
