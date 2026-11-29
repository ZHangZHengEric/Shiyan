"""Transformers checkpoint format and Trainer interface for Shiyan-2 pretraining."""

from dataclasses import asdict

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel, TrainerCallback

from transformers.modeling_outputs import CausalLMOutput

from .model import Shiyan2Config, Shiyan2ForCausalLM
from .routing import BLOCK, WINDOW


class Shiyan2PretrainConfig(PretrainedConfig):
    model_type = "shiyan2"

    def __init__(self, backbone=None, pretrain_length=2048, gate_temperature=1.0, **kwargs):
        super().__init__(**kwargs)
        backbone = dict(backbone or {})
        if "router_samples" in backbone:  # checkpoint from the sampled teacher objective
            for name in ("router_samples", "opening_cost", "router_loss_weight"):
                backbone.pop(name, None)
        cfg = Shiyan2Config(**backbone)
        self.gate_temperature = gate_temperature
        self.backbone = asdict(cfg)
        self.pretrain_length = pretrain_length
        if not 2 <= pretrain_length <= cfg.context_length:
            raise ValueError("Pretraining length must fit within the model context")


class Shiyan2PretrainModel(PreTrainedModel):
    config_class = Shiyan2PretrainConfig
    base_model_prefix = "backbone"
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.backbone = Shiyan2ForCausalLM(Shiyan2Config(**config.backbone))

    def forward(self, input_ids, labels=None, gate_validation=False, gate_generator=None):
        # Packed pretraining rows have no padding. The dataset masks document
        # starts in labels; the backbone handles the next-token shift itself.
        if gate_validation:
            return self.gate_validation(input_ids, labels, gate_generator)
        out = self.backbone(input_ids, labels=labels, temperature=self.config.gate_temperature)
        return CausalLMOutput(loss=out.loss, logits=out.logits)

    @torch.no_grad()
    def gate_validation(self, input_ids, labels, generator):
        # Return per-example sums so Trainer can discard distributed sampler padding.
        batch, length = labels.shape
        valid = F.pad(labels[:, 1:] != -100, (0, 1))
        old_end = (torch.arange(length, device=labels.device) + 1 - WINDOW).clamp_min(0)
        def nll(out):
            return F.cross_entropy(out.logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                                   reduction="none").sum(1)
        hard = self.backbone(input_ids, soft_gates=False, trace_routing=True)
        hard_nll = nll(hard)
        counts, reads = [], []
        for trace in hard.opened_blocks:
            b, pos, block = trace.unbind(1)
            counts.append(torch.bincount(b * length + pos, minlength=batch * length).reshape(batch, length))
            read = (old_end[pos] - block * BLOCK).clamp(0, BLOCK) * valid[b, pos]
            reads.append(torch.zeros_like(labels[:, 0]).scatter_add_(0, b, read))
        del hard
        soft_nll = nll(self.backbone(input_ids, soft_gates=True, temperature=self.config.gate_temperature))
        random_nll = nll(self.backbone(input_ids, random_counts=counts, generator=generator))
        targets = valid.sum(1)
        rows = torch.stack([targets, hard_nll, soft_nll, random_nll, (valid * old_end).sum(1), *reads], 1)
        return CausalLMOutput(loss=hard_nll.sum() / targets.sum().clamp_min(1), logits=rows)


def gate_metrics(prediction):
    targets, hard, soft, random, available, *reads = prediction.predictions.sum(axis=0, dtype="float64")
    denom = max(1, targets)
    metrics = {"hard_lm_loss": hard / denom, "soft_lm_loss": soft / denom,
               "random_lm_loss": random / denom, "hard_minus_soft": (hard-soft) / denom,
               "hard_old_tokens_per_layer_query": sum(reads) / (len(reads) * denom)}
    for i, read in enumerate(reads, 1):
        metrics[f"hard_read_fraction_layer_{i}"] = read / max(1, available)
    return metrics


class GateTemperature(TrainerCallback):
    """Use restored optimizer step, so accumulation and restart keep the same schedule."""
    def on_step_begin(self, args, state, control, model, **kwargs):
        progress = state.global_step / max(1, state.max_steps - 1)
        anneal = min(1., max(0., 2 * progress - 1))
        model.config.gate_temperature = 1.0 - 0.75 * anneal


class GateEvaluationMixin:
    def evaluation_loop(self, *args, **kwargs):
        # Comparable baselines across evaluations; validation never advances training RNG.
        self.gate_generator = torch.Generator(device=self.args.device).manual_seed(44 + self.args.process_index)
        return super().evaluation_loop(*args, **kwargs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        diagnostics = dict(inputs, gate_validation=True, gate_generator=self.gate_generator)
        return super().prediction_step(model, diagnostics, prediction_loss_only, ignore_keys)
