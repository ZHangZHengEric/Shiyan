#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
  printf 'Usage: bash %s PACKED_DATA TOKENIZER_DIR OUTPUT_DIR TRAINER_ARGS...\n' "$0" >&2
  exit 2
fi
data=$1
tokenizer=$2
output=$3
shift 3

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-4}" -m shiyan.train \
  --stage pretrain --train_file "$data/train" --validation_file "$data/validation" \
  --tokenizer_dir "$tokenizer" --output_dir "$output" \
  --bf16 true --attention_backend packed_sliding_flex --max_seq_length 8192 \
  --moe_expert_backend grouped \
  --gradient_checkpointing false --per_device_train_batch_size 2 --gradient_accumulation_steps 16 \
  --per_device_eval_batch_size 2 --dataloader_num_workers 2 --dataloader_persistent_workers true \
  --dataloader_prefetch_factor 8 --accelerator_config '{"non_blocking":true}' \
  --learning_rate 0.0001 --lr_scheduler_type cosine --warmup_steps 100 \
  --eval_on_start true --eval_strategy steps --eval_steps 500 \
  --save_strategy steps --save_steps 500 --save_total_limit 4 \
  --logging_first_step true --logging_steps 20 --include_num_input_tokens_seen true \
  --disable_tqdm true --seed 44 --report_to "${SHIYAN_REPORT_TO:-none}" \
  --run_name "${SHIYAN_RUN_NAME:-$(basename -- "$output")}" "$@"
