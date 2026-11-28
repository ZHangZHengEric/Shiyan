"""Causal language model with sliding-window attention, global block attention and sparse readout."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .readout import BLOCK, EvidenceAttention, EvidenceCache


@dataclass(frozen=True)
class Shiyan2Config:
    vocab_size: int = 16384
    width: int = 512
    local_ffn: int = 1152
    global_ffn: int = 1760
    context_length: int = 2048

    def __post_init__(self):
        if min(self.vocab_size, self.width, self.local_ffn, self.global_ffn, self.context_length) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.width % 16:
            raise ValueError("Eight query heads with RoPE require width divisible by 16")


@dataclass
class Shiyan2Cache:
    encoder: tuple[tuple[Tensor, Tensor], ...]
    blocks: tuple[tuple[Tensor, Tensor], ...]
    context: Tensor
    decoder: tuple[tuple[Tensor, Tensor], ...]
    evidence: EvidenceCache


@dataclass
class Shiyan2Output:
    logits: Tensor
    loss: Tensor | None
    cache: Shiyan2Cache | None


class SwiGLU(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        value, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(value * F.silu(gate))


LOCAL_WINDOW = 64


def rope_angles(positions, dim):
    frequency = 10000.0 ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    phase = (positions.float()[:, None] * frequency).repeat(1, 2)
    return phase.cos(), phase.sin()


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-right, left), dim=-1) * sin.to(x.dtype)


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


def local_stack(layers, x, past, angles, use_cache):
    buffers = []
    for i, layer in enumerate(layers):
        x, kv = layer(x, None if past is None else past[i], angles)
        if use_cache:
            # The next query supplies its own K/V. Clone tails to release prefill storage.
            buffers.append(tuple(t[:, :, -(LOCAL_WINDOW - 1):].clone() for t in kv))
    return x, tuple(buffers)


class Shiyan2ForCausalLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or Shiyan2Config()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.encoder = nn.ModuleList(AttentionLayer(cfg, kv_heads=4, intermediate=cfg.local_ffn) for _ in range(3))
        self.blocks = nn.ModuleList(AttentionLayer(cfg, kv_heads=2, intermediate=cfg.global_ffn) for _ in range(6))
        self.decoder = nn.ModuleList(AttentionLayer(cfg, kv_heads=4, intermediate=cfg.local_ffn) for _ in range(3))
        self.readout = EvidenceAttention(cfg.width, heads=8)
        self.final_norm = nn.RMSNorm(cfg.width, eps=1e-6)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def block_context(self, encoded, offset, past, use_cache):
        batch, length, width = encoded.shape
        previous = encoded.new_zeros(batch, 1, width) if past is None else past.context
        # The input at absolute position 15 (zero-based) completes the first block.
        summaries = encoded[:, (BLOCK - 1 - offset % BLOCK)::BLOCK]
        block_cache = () if past is None else past.blocks
        if summaries.size(1) == 0:
            return previous.expand(-1, length, -1), previous, block_cache

        first = offset // BLOCK
        ids = torch.arange(first, first + summaries.size(1), device=encoded.device)
        angles = rope_angles(ids, width // 8)
        allowed = torch.arange(first + ids.numel(), device=ids.device) <= ids[:, None]
        updated = []
        for i, layer in enumerate(self.blocks):
            summaries, kv = layer(summaries, block_cache[i] if block_cache else None, angles, block_mask=allowed)
            if use_cache:
                k, v = kv
                # On the first call V is a slice of the larger fused QKV projection.
                updated.append((k, v if block_cache else v.clone()))
        contexts = torch.cat((previous, summaries), dim=1)
        slots = (torch.arange(length, device=ids.device) + offset % BLOCK + 1) // BLOCK
        latest = summaries[:, -1:].clone() if use_cache else None
        return contexts.index_select(1, slots), latest, tuple(updated)

    def forward(self, input_ids, labels=None, *, past=None, use_cache=False, full_readout=False):
        """Process new unpadded token IDs. Logits at i predict the token at i+1."""
        offset = 0 if past is None else past.evidence.keys.size(1)
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.context_length - offset:
            raise ValueError("Expected [batch, new_tokens] within the context limit")
        if labels is not None and (past is not None or labels.shape != input_ids.shape):
            raise ValueError("Training requires full sequences and labels shaped like input_ids")
        if past is not None and past.context.size(0) != input_ids.size(0):
            raise ValueError("Cached and new inputs must have the same batch size")
        positions = torch.arange(offset, offset + input_ids.size(1), device=input_ids.device)
        angles = rope_angles(positions, self.config.width // 8)
        encoded, enc_cache = local_stack(self.encoder, self.embedding(input_ids),
                                         past.encoder if past else None, angles, use_cache)
        contexts, latest, block_cache = self.block_context(encoded, offset, past, use_cache)
        hidden, dec_cache = local_stack(self.decoder, encoded + contexts,
                                        past.decoder if past else None, angles, use_cache)
        hidden, evidence = self.readout(hidden, encoded, past.evidence if past else None, full_readout, use_cache)
        logits = F.linear(self.final_norm(hidden), self.embedding.weight)
        loss = None
        if labels is not None:
            targets = labels[:, 1:].reshape(-1)
            predictions = logits[:, :-1].reshape(-1, logits.size(-1)).float()
            total = F.cross_entropy(predictions, targets, ignore_index=-100, reduction="sum")
            loss = total / (targets != -100).sum().clamp_min(1)
        cache = Shiyan2Cache(enc_cache, block_cache, latest, dec_cache, evidence) if use_cache else None
        return Shiyan2Output(logits, loss, cache)
