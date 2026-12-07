#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  echo "Usage: bash model/shiyan-2/pretrain.sh PACKED_ROOT TOKENIZER_DIR OUTPUT_DIR [TRAINER_ARGS...]" >&2
  exit 2
fi
data=$1
tokenizer=$2
output=$3
shift 3
here="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$here/..${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-1}" "$here/pretrain.py" \
  --train_file "$data/train" --validation_file "$data/validation" \
  --tokenizer_dir "$tokenizer" --output_dir "$output" --max_seq_length 2048 \
  --bf16 true --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 --learning_rate 0.0003 --lr_scheduler_type cosine \
  --num_train_epochs 1 --eval_on_start true --eval_strategy steps --eval_steps 500 --save_steps 500 \
  --save_total_limit 3 --logging_steps 10 --logging_first_step true --seed 44 \
  --dataloader_num_workers 0 --report_to none "$@"
