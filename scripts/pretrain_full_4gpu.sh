#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
  printf 'Usage: bash %s PACKED_DATA TOKENIZER_DIR INIT_CHECKPOINT OUTPUT_DIR [TRAINER_ARGS...]\n' "$0" >&2
  exit 2
fi
data=$1
tokenizer=$2
checkpoint=$3
output=$4
shift 4

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to four GPUs}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+){3}$ ]] ||
   [[ $(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | sort -nu | wc -l) -ne 4 ]]; then
  printf 'Select four distinct GPUs.\n' >&2
  exit 2
fi

distributed_args=()
case "${SHIYAN_DISTRIBUTED_BACKEND:-zero2}" in
  ddp) distributed_args+=(--ddp_find_unused_parameters false) ;;
  zero2) distributed_args+=(--deepspeed "$repo_dir/configs/zero2.json") ;;
  *) printf 'SHIYAN_DISTRIBUTED_BACKEND must be ddp or zero2.\n' >&2; exit 2 ;;
esac

interval=500
exec torchrun --standalone --nproc-per-node=4 -m shiyan.train \
  --train_file "$data/train" --validation_file "$data/validation" \
  --tokenizer_dir "$tokenizer" --init_from "$checkpoint" --output_dir "$output" \
  --stage pretrain --bf16 true --attention_backend packed_sliding_flex --max_seq_length 2048 \
  --gradient_checkpointing false --per_device_train_batch_size 16 --gradient_accumulation_steps 16 \
  --per_device_eval_batch_size 4 --dataloader_num_workers 2 --dataloader_persistent_workers true \
  --dataloader_prefetch_factor 8 --accelerator_config '{"non_blocking":true}' \
  --num_train_epochs 20 --learning_rate 0.0003 --lr_scheduler_type cosine --warmup_steps 500 \
  --eval_on_start true --eval_strategy steps --eval_steps "$interval" \
  --save_strategy steps --save_steps "$interval" --save_total_limit 4 \
  --logging_first_step true --logging_steps 20 --include_num_input_tokens_seen true \
  --disable_tqdm true --seed 44 --report_to "${SHIYAN_REPORT_TO:-none}" \
  --run_name "${SHIYAN_RUN_NAME:-$(basename -- "$output")}" "${distributed_args[@]}" "$@"
