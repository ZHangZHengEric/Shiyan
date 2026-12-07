"""Pretrain Shiyan-2 on the same packed data and tokenizer as the Shiyan baseline."""

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Subset
from transformers import AutoTokenizer, HfArgumentParser, Trainer, TrainingArguments, default_data_collator, set_seed
from transformers.trainer_utils import get_last_checkpoint

from shiyan.data import PackedTokenDataset, build_dataset
from shiyan.tokenizer import CONTROL
from shiyan.train import PackedTokenTrainer, tokenizer_definition
from shiyan2.training import (GateEvaluationMixin, GateTemperature, Shiyan2PretrainConfig,
                              Shiyan2PretrainModel, gate_metrics)


class GateTrainer(GateEvaluationMixin, Trainer):
    pass


class PackedGateTrainer(GateEvaluationMixin, PackedTokenTrainer):
    pass


@dataclass
class PretrainArguments:
    train_file: str
    tokenizer_dir: str
    validation_file: str | None = None
    max_seq_length: int = 2048
    max_eval_samples: int | None = None


def main():
    parser = HfArgumentParser((PretrainArguments, TrainingArguments))
    data, args = parser.parse_args_into_dataclasses()
    if args.eval_strategy != "no" and not data.validation_file:
        parser.error("Pass --validation_file when scheduling evaluation")
    if data.max_eval_samples is not None and data.max_eval_samples < 1:
        parser.error("--max_eval_samples must be positive")
    if args.label_smoothing_factor or not args.remove_unused_columns:
        parser.error("Packed training requires the model's own loss and unused-column removal")

    output = Path(args.output_dir)
    resume = args.resume_from_checkpoint
    if resume == "latest":
        resume = get_last_checkpoint(str(output)) if output.is_dir() else None
        if not resume:
            parser.error(f"No checkpoint under {output}")
    if not resume and output.is_dir() and any(output.iterdir()) and not args.overwrite_output_dir:
        parser.error(f"{output} is not empty; use a fresh directory or --resume_from_checkpoint latest")

    tokenizer = AutoTokenizer.from_pretrained(data.tokenizer_dir, local_files_only=True)
    if any(getattr(tokenizer, key) != token for key, token in CONTROL.items()):
        parser.error("Expected a Shiyan tokenizer")
    if resume:
        checkpoint = Path(resume)
        if not (checkpoint / "trainer_state.json").is_file():
            parser.error(f"Checkpoint is missing Trainer state: {checkpoint}")
        # HF Trainer accepts weight-only folders but can silently restart AdamW.
        if not args.deepspeed and not args.fsdp and not all(
            (checkpoint / name).is_file() for name in ("optimizer.pt", "scheduler.pt")
        ):
            parser.error(f"Checkpoint is missing optimizer or scheduler state: {checkpoint}")
        settings, _ = Shiyan2PretrainConfig.get_config_dict(resume, local_files_only=True)
        if settings.get("model_type") != "shiyan2":
            parser.error("Resume requires a Shiyan-2 checkpoint")
        config = Shiyan2PretrainConfig.from_dict(settings)
        if config.pretrain_length != data.max_seq_length:
            parser.error("Use the checkpoint's pretraining sequence length when resuming")
        saved = AutoTokenizer.from_pretrained(resume, local_files_only=True)
        if tokenizer_definition(saved) != tokenizer_definition(tokenizer):
            parser.error("The checkpoint and the training run require the same tokenizer")
    else:
        config = Shiyan2PretrainConfig(backbone={"vocab_size": max(tokenizer.get_vocab().values()) + 1},
                                       pretrain_length=data.max_seq_length)

    set_seed(args.seed)
    with args.main_process_first(desc="prepare Shiyan-2 pretraining data"):
        dataset = build_dataset(data.train_file, "pretrain", tokenizer, data.max_seq_length)
        validation = (build_dataset(data.validation_file, "pretrain", tokenizer, data.max_seq_length)
                      if data.validation_file else None)
        if validation is not None and data.max_eval_samples is not None:
            validation = Subset(validation, range(min(data.max_eval_samples, len(validation))))

    model = Shiyan2PretrainModel(config)
    args.prediction_loss_only = False
    trainer_class = GateTrainer
    if isinstance(dataset, PackedTokenDataset) and args.include_num_input_tokens_seen == "all":
        args.include_num_input_tokens_seen = "no"
        trainer_class = PackedGateTrainer
    if args.process_index == 0:
        print(f"Shiyan-2: {model.num_parameters():,} parameters, {data.max_seq_length} tokens per sample",
              flush=True)
    trainer = trainer_class(model=model, args=args, train_dataset=dataset, eval_dataset=validation,
                            processing_class=tokenizer, data_collator=default_data_collator,
                            callbacks=[GateTemperature()], compute_metrics=gate_metrics)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model()
    trainer.save_state()
    trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
