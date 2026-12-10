import json
import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint, speed_metrics

from shiyan.agent import AGENT_OUTPUT_TOKENS, AGENT_TEMPLATE
from shiyan.data import PackedTokenDataset, build_dataset
from shiyan.tokenizer import CONTROL, RESERVED_TOKENS, SPECIAL_TOKENS


PACKED_SLIDING_BACKEND = "packed_sliding_flex"


@dataclass
class InputArguments:
    train_file: str
    tokenizer_dir: str
    model_config: str | None = None
    validation_file: str | None = None
    stage: str = "pretrain"
    sft_format: str = "extraction"
    max_seq_length: int = 2048
    init_from: str | None = None
    attention_backend: str = "sdpa"
    attention_layout: str | None = None
    moe_expert_backend: str = "eager"


def tokenizer_definition(tokenizer) -> dict:
    definition = json.loads(tokenizer.backend_tokenizer.to_str())
    # Trainer can save the backend after a batch has set its transient padding options.
    definition.pop("padding", None)
    definition.pop("truncation", None)
    return definition


def packed_sliding_collator(features):
    batch = default_data_collator(features)
    # The pretraining dataset packs unpadded tokens with contiguous positions.
    batch["shiyan_packed_pretrain"] = True
    return batch


class PackedTokenTrainer(Trainer):
    """Count packed tokens with one collective per optimizer update."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._local_input_tokens = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        self._local_input_tokens += inputs["input_ids"].numel()
        if self.accelerator.sync_gradients:
            tokens = torch.tensor(self._local_input_tokens, device=self.args.device, dtype=torch.int64)
            self.state.num_input_tokens_seen += self.accelerator.reduce(tokens, reduction="sum").item()
            self._local_input_tokens = 0
        return loss

    def log(self, logs, start_time=None):
        logs["num_input_tokens_seen"] = self.state.num_input_tokens_seen
        if start_time is not None:
            logs.update(speed_metrics("train", start_time, num_tokens=self.state.num_input_tokens_seen))
        super().log(logs, start_time)


class MoeBalanceCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        # Counts cover the entire accumulated optimizer step, including every rank.
        counts = model.take_route_counts()
        if counts is not None:
            counts = self.trainer.accelerator.reduce(counts, reduction="sum")
            model.update_expert_bias(counts[:, 1])
            self.trainer._moe_log_counts += counts


class MoeRoutingMetrics:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._moe_log_counts = 0
        self.add_callback(MoeBalanceCallback(self))

    def log(self, logs, start_time=None):
        if "loss" in logs and isinstance(self._moe_log_counts, torch.Tensor):
            counts = self._moe_log_counts.cpu()
            self._moe_log_counts = 0
            natural, dispatched, supervised = counts.unbind(dim=1)
            logs["moe/natural_empty_slots"] = (natural == 0).sum().item()
            logs["moe/dispatched_empty_slots"] = (dispatched == 0).sum().item()
            logs["moe/supervised_empty_slots"] = (supervised == 0).sum().item()
            for layer, (potential, actual, targets) in enumerate(zip(natural, dispatched, supervised, strict=True)):
                share = actual / actual.sum().clamp_min(1)
                logs[f"moe/layer_{layer}/natural_min_tokens"] = potential.min().item()
                logs[f"moe/layer_{layer}/dispatched_min_tokens"] = actual.min().item()
                logs[f"moe/layer_{layer}/supervised_min_tokens"] = targets.min().item()
                logs[f"moe/layer_{layer}/dispatched_max_share"] = share.max().item()
        super().log(logs, start_time)


class MoeTrainer(MoeRoutingMetrics, Trainer):
    pass


class PackedMoeTrainer(MoeRoutingMetrics, PackedTokenTrainer):
    pass


def main() -> None:
    parser = HfArgumentParser((InputArguments, TrainingArguments))
    inputs, training = parser.parse_args_into_dataclasses()
    if inputs.stage not in {"pretrain", "sft"}:
        parser.error("--stage must be pretrain or sft")
    if inputs.sft_format not in {"extraction", "agent"} or (inputs.sft_format == "agent" and inputs.stage != "sft"):
        parser.error("--sft_format agent requires --stage sft")
    if inputs.attention_backend not in {"eager", "sdpa", "flash_attention_2", PACKED_SLIDING_BACKEND}:
        parser.error("unsupported --attention_backend")
    use_packed_sliding = inputs.attention_backend == PACKED_SLIDING_BACKEND
    if use_packed_sliding and inputs.stage != "pretrain":
        parser.error("packed_sliding_flex requires --stage pretrain")
    if inputs.attention_layout not in {None, "global"}:
        parser.error("--attention_layout must be global or omitted")
    if inputs.init_from and training.resume_from_checkpoint:
        parser.error("--init_from and --resume_from_checkpoint are mutually exclusive")
    if training.do_eval and not inputs.validation_file:
        parser.error("evaluation requires --validation_file")
    if training.save_only_model and training.resume_from_checkpoint:
        parser.error("full training resume requires optimizer state")
    if training.label_smoothing_factor:
        parser.error("label smoothing is unavailable for this causal LM training entry point")

    output = Path(training.output_dir)
    resume = training.resume_from_checkpoint
    if resume == "latest":
        resume = get_last_checkpoint(str(output)) if output.is_dir() else None
        if not resume:
            parser.error(f"no Trainer checkpoint found in {output}")
    if resume and not Path(resume).is_dir():
        parser.error(f"checkpoint directory does not exist: {resume}")
    if not resume and not training.overwrite_output_dir and output.is_dir() and any(output.iterdir()):
        parser.error(f"{output} is not empty; specify a checkpoint or a new output directory")

    set_seed(training.seed)
    tokenizer = AutoTokenizer.from_pretrained(inputs.tokenizer_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    vocab = tokenizer.get_vocab()
    if not tokenizer.chat_template or any(
        token not in vocab or token not in tokenizer.all_special_tokens for token in SPECIAL_TOKENS
    ):
        parser.error("expected a tokenizer produced by shiyan-tokenizer")
    for name, token in CONTROL.items():
        if getattr(tokenizer, name) != token:
            parser.error(f"incorrect tokenizer {name}")

    if inputs.sft_format == "agent":
        if any(t not in tokenizer.all_special_tokens for t in (*AGENT_OUTPUT_TOKENS, "<|think_start|>", "<|tool|>")):
            parser.error("agent SFT requires the Shiyan reasoning and tool tokens")
        tokenizer.chat_template = AGENT_TEMPLATE
    elif inputs.stage == "sft" and tokenizer.chat_template == AGENT_TEMPLATE:
        tokenizer.chat_template = files("shiyan").joinpath("chat_template.jinja").read_text(encoding="utf-8")
    source = resume or inputs.init_from
    if source:
        saved_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if tokenizer_definition(saved_tokenizer) != tokenizer_definition(tokenizer):
            parser.error("the checkpoint and training run must use the same tokenizer")
        if resume and saved_tokenizer.chat_template != tokenizer.chat_template:
            parser.error("resuming training requires the original chat template")
    config_path = resume or inputs.model_config or inputs.init_from
    if not config_path:
        parser.error("--model_config is required when training from scratch")
    from shiyan.moe import ShiyanMoeConfig, register_moe

    register_moe()
    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    use_moe = isinstance(config, ShiyanMoeConfig)
    if inputs.moe_expert_backend not in {"eager", "grouped"}:
        parser.error("--moe_expert_backend must be eager or grouped")
    if inputs.moe_expert_backend == "grouped":
        if not use_moe or training.device.type != "cuda" or not training.bf16:
            parser.error("grouped expert projections require Shiyan MoE on CUDA with --bf16 true")
        if torch.cuda.get_device_capability(training.device)[0] < 8:
            parser.error("grouped expert projections require CUDA compute capability 8.0 or later")
    if config.model_type != "qwen3" and not use_moe:
        parser.error("expected a Qwen3 or Shiyan MoE model configuration")
    source_config = (
        AutoConfig.from_pretrained(source, local_files_only=True) if source and config_path != source else config
    )
    if source_config.model_type != config.model_type:
        parser.error("model and checkpoint types differ; convert the dense checkpoint with scripts/upcycle_moe.py")
    if use_moe:
        if (source_config.num_experts, source_config.num_expert_groups) != (config.num_experts, config.num_expert_groups):
            parser.error("the checkpoint and training configuration must use the same expert layout")
        if training.deepspeed or training.fsdp:
            parser.error("Shiyan MoE training currently uses DDP")
        if training.ddp_find_unused_parameters is False:
            parser.error("Shiyan MoE requires DDP unused-parameter detection")
        training.ddp_find_unused_parameters = True
        if training.gradient_checkpointing:
            options = training.gradient_checkpointing_kwargs or {}
            if options.get("use_reentrant"):
                parser.error("Shiyan MoE requires non-reentrant gradient checkpointing")
            training.gradient_checkpointing_kwargs = {**options, "use_reentrant": False}
    if inputs.attention_layout == "global":
        if source:
            parser.error("the global layout override is for fresh experiments")
        config.layer_types = ["full_attention"] * config.num_hidden_layers
        config.use_sliding_window = False
        config.sliding_window = None
    if not 2 <= inputs.max_seq_length <= config.max_position_embeddings:
        parser.error("--max_seq_length must be between 2 and max_position_embeddings")
    tokenizer_vocab_size = max(vocab.values()) + 1
    if tokenizer_vocab_size > config.vocab_size:
        parser.error("the tokenizer vocabulary exceeds the model embedding size")
    if not source:
        config.vocab_size = tokenizer_vocab_size
    elif config_path != source:
        config.vocab_size = source_config.vocab_size
    if inputs.max_seq_length > 8192 and inputs.attention_backend != "flash_attention_2":
        parser.error("sequences longer than 8192 require --attention_backend flash_attention_2")
    for name in CONTROL:
        setattr(config, f"{name}_id", getattr(tokenizer, f"{name}_id"))

    with training.main_process_first(desc="tokenize training data"):
        train_data = build_dataset(inputs.train_file, inputs.stage, tokenizer, inputs.max_seq_length, inputs.sft_format)
        validation_data = (
            build_dataset(inputs.validation_file, inputs.stage, tokenizer, inputs.max_seq_length, inputs.sft_format)
            if inputs.validation_file else None
        )

    config.use_cache = False
    if use_packed_sliding:
        from shiyan.attention import register_packed_sliding_attention

        register_packed_sliding_attention(PACKED_SLIDING_BACKEND)
    model_options = {"config": config, "attn_implementation": inputs.attention_backend}
    if inputs.init_from:
        model = AutoModelForCausalLM.from_pretrained(
            inputs.init_from, local_files_only=True, **model_options
        )
    else:
        # Trainer restores the model and optimizer from a full resume checkpoint.
        model = AutoModelForCausalLM.from_config(**model_options)
    if use_moe:
        for layer in model.model.layers:
            layer.mlp.expert_backend = inputs.moe_expert_backend
    reserved_ids = {vocab[token] for token in RESERVED_TOKENS if token in vocab}
    if reserved_ids:
        suppressed = reserved_ids.union(model.generation_config.suppress_tokens or ())
        if inputs.sft_format == "agent":
            suppressed.difference_update(vocab[token] for token in AGENT_OUTPUT_TOKENS)
            model.generation_config.eos_token_id = [vocab["<|im_end|>"], tokenizer.eos_token_id]
        model.generation_config.suppress_tokens = sorted(suppressed)
    if training.process_index == 0:
        print(f"Trainable parameters: {model.num_parameters(only_trainable=True):,}", flush=True)
        if use_moe:
            _, active = model.parameter_counts()
            print(f"Active parameters per token: {active:,}", flush=True)
    training.prediction_loss_only = True
    callbacks = []
    if "swanlab" in training.report_to:
        # The bundled Transformers callback relies on SwanLab's older get_run behavior.
        from swanlab.integration.transformers import SwanLabCallback

        training.report_to = [name for name in training.report_to if name != "swanlab"]
        callbacks.append(SwanLabCallback(
            project=os.getenv("SHIYAN_SWANLAB_PROJECT", "shiyan"),
            workspace=os.getenv("SHIYAN_SWANLAB_WORKSPACE"),
            experiment_name=training.run_name,
            log_dir=os.getenv("SHIYAN_SWANLAB_LOG_DIR"),
        ))
    if use_packed_sliding:
        data_collator = packed_sliding_collator
    elif inputs.stage == "pretrain":
        data_collator = default_data_collator
    else:
        data_collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)
    trainer_class = MoeTrainer if use_moe else Trainer
    if isinstance(train_data, PackedTokenDataset) and training.include_num_input_tokens_seen == "all":
        # Disable Trainer's per-microbatch token gather; the update still counts each input on every rank.
        training.include_num_input_tokens_seen = "no"
        trainer_class = PackedMoeTrainer if use_moe else PackedTokenTrainer
    trainer = trainer_class(
        model=model,
        args=training,
        processing_class=tokenizer,
        callbacks=callbacks,
        data_collator=data_collator,
        train_dataset=train_data,
        eval_dataset=validation_data,
    )
    trainer.train(resume_from_checkpoint=resume)
    if inputs.stage == "sft":
        model.generation_config.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    model.config.use_cache = True
    model.generation_config.use_cache = True
    trainer.save_model()
    trainer.save_state()
    trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
