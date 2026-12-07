"""Six identical causal layers with query-dependent coarse-to-fine attention."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .layers import SwiGLU, rope_angles, rotate
from .routing import (BLOCK, WINDOW, LayerMemory, extend_memory, hierarchical_attention,
                      soft_attention)


@dataclass(frozen=True)
class Shiyan2Config:
    vocab_size: int = 16384
    width: int = 512
    intermediate: int = 3536
    context_length: int = 262144
    router_loss_weight: float = 0.01

    def __post_init__(self):
        if min(self.vocab_size, self.width, self.intermediate, self.context_length) <= 0 or self.width % 16:
            raise ValueError("Expected positive dimensions and width divisible by 16")
        if not isfinite(self.router_loss_weight) or self.router_loss_weight < 0:
            raise ValueError("Expected finite nonnegative read cost weight")


@dataclass
class Shiyan2Cache:
    layers: tuple[LayerMemory, ...]


@dataclass
class Shiyan2Output:
    logits: Tensor
    loss: Tensor | None
    cache: Shiyan2Cache | None
    lm_loss: Tensor | None
    router_loss: Tensor | None
    opened_blocks: tuple[Tensor, ...] | None = None  # [batch id, absolute query position, old block id]


class HierarchicalLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.width // 8
        self.gate_bias = nn.Parameter(torch.full((2,), -1.0))  # coarse, fine
        self.norm = nn.RMSNorm(cfg.width, eps=1e-6)
        self.qkv = nn.Linear(cfg.width, cfg.width + 2 * self.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ffn_norm = nn.RMSNorm(cfg.width, eps=1e-6)
        self.ffn = SwiGLU(cfg.width, cfg.intermediate)

    def forward(self, hidden, positions, angles, past, full, trace, temperature, cost_mask, counts, generator):
        q, k, v = self.qkv(self.norm(hidden)).split([hidden.size(-1), self.dim, self.dim], -1)
        q = self.q_norm(q.unflatten(-1, (8, self.dim)))
        k = self.k_norm(k)
        memory = extend_memory(past, k, rotate(k, *angles), v)
        # Content keys route independently of RoPE phase; exact token attention uses RoPE.
        token_q = rotate(q, *(a[:, None, :] for a in angles))
        if temperature is not None:
            mixed, auxiliary = soft_attention(q, token_q, memory, positions, self.gate_bias, temperature, cost_mask)
        else:
            mixed = hierarchical_attention(q, token_q, memory, positions, self.gate_bias, full, trace, counts, generator)
            auxiliary = None
        hidden = hidden + self.out(mixed.flatten(2))
        return hidden + self.ffn(self.ffn_norm(hidden)), memory, auxiliary


class Shiyan2ForCausalLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or Shiyan2Config()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.layers = nn.ModuleList(HierarchicalLayer(cfg) for _ in range(6))
        self.final_norm = nn.RMSNorm(cfg.width, eps=1e-6)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids, labels=None, *, past=None, use_cache=False, full_readout=False, trace_routing=False,
                soft_gates=None, temperature=1.0, random_counts=None, generator=None, last_logit_only=None):
        """Cached eval without labels returns [batch, 1, vocab] by default.

        Pass last_logit_only=False to score every position while building a cache.
        The full input always passes through every layer and updates all requested KV.
        """
        if last_logit_only is None:
            last_logit_only = use_cache and not self.training and labels is None
        if last_logit_only and labels is not None:
            raise ValueError("Next-token loss requires logits at all labeled positions")
        if soft_gates is None:
            soft_gates = self.training and labels is not None and not full_readout
        if soft_gates and (not isfinite(temperature) or temperature <= 0):
            raise ValueError("Soft gate temperature must be positive and finite")
        if soft_gates and (full_readout or trace_routing or random_counts is not None):
            raise ValueError("Soft, full and discrete routing are separate modes")
        if trace_routing and full_readout:
            raise ValueError("Tracing block selection requires sparse readout")
        offset = 0 if past is None else past.layers[0].keys.size(1)
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.context_length - offset:
            raise ValueError("Expected [batch, new_tokens] within the context limit")
        if past is not None and past.layers[0].keys.size(0) != input_ids.size(0):
            raise ValueError("Cached and new inputs must have the same batch size")
        if labels is not None and (past is not None or labels.shape != input_ids.shape):
            raise ValueError("Training requires full sequences and labels shaped like input_ids")
        positions = torch.arange(offset, offset + input_ids.size(1), device=input_ids.device)
        angles = rope_angles(positions, self.config.width // 8)
        hidden = self.embedding(input_ids)
        cost_mask = None
        if soft_gates and self.training and labels is not None:
            cost_mask = F.pad(labels[:, 1:] != -100, (0, 1))
            old = (positions + 1 - WINDOW).clamp_min(0)
            capacity = (cost_mask * (old + (old + BLOCK - 1) // BLOCK)).sum().clamp_min(1)
        auxiliaries = []
        caches = []
        traces = []
        for i, layer in enumerate(self.layers):
            trace = [] if trace_routing else None
            hidden, memory, auxiliary = layer(
                hidden, positions, angles, past.layers[i] if past else None, full_readout, trace,
                temperature if soft_gates else None, cost_mask,
                None if random_counts is None else random_counts[i], generator)
            if cost_mask is not None:
                auxiliaries.append(auxiliary / capacity)
            if trace_routing:
                traces.append(torch.cat(trace) if trace else positions.new_empty((0, 3)))
            if use_cache:
                caches.append(memory)
        if last_logit_only:
            hidden = hidden[:, -1:, :]
        logits = F.linear(self.final_norm(hidden), self.embedding.weight)
        lm_loss = None
        if labels is not None:
            targets = labels[:, 1:].reshape(-1)
            total = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), targets,
                                    ignore_index=-100, reduction="sum")
            lm_loss = total / (targets != -100).sum().clamp_min(1)
        router_loss = torch.stack(auxiliaries).mean() if auxiliaries else None
        loss = lm_loss if router_loss is None else lm_loss + self.config.router_loss_weight * router_loss
        return Shiyan2Output(logits, loss, Shiyan2Cache(tuple(caches)) if use_cache else None,
                            lm_loss, router_loss, tuple(traces) if trace_routing else None)
