#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
  printf 'Usage: bash %s PACKED_DATA TOKENIZER_DIR OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
data=$1
tokenizer=$2
output=$3
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to two GPUs}"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#gpus[@]} != 2 )) || [[ "${gpus[0]}" == "${gpus[1]}" ]]; then
  printf 'Select two distinct GPUs.\n' >&2
  exit 2
fi
export NPROC_PER_NODE=2
interval=500

exec bash "$script_dir/pretrain.sh" \
  --tokenizer_dir "$tokenizer" --train_file "$data/train" \
  --validation_file "$data/validation" --output_dir "$output" \
  --attention_backend packed_sliding_flex --max_seq_length 2048 --gradient_checkpointing false \
  --per_device_train_batch_size 16 --gradient_accumulation_steps 16 --per_device_eval_batch_size 4 \
  --dataloader_num_workers 2 --dataloader_persistent_workers true \
  --num_train_epochs 20 --logging_steps 20 --logging_first_step true --include_num_input_tokens_seen true \
  --eval_strategy steps --eval_steps "$interval" --eval_on_start true --learning_rate 0.0003 \
  --lr_scheduler_type cosine --warmup_steps 500 --disable_tqdm true --seed 44 \
  --save_strategy steps --save_steps "$interval" --save_total_limit 4 \
  --run_name "${SHIYAN_RUN_NAME:-$(basename -- "$output")}"
