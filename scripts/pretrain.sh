#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-1}" -m shiyan.train \
  --model_config "$repo_dir/configs/model-44m.json" \
  --deepspeed "$repo_dir/configs/zero2.json" --bf16 true \
  --gradient_checkpointing true --report_to "${SHIYAN_REPORT_TO:-none}" "$@" --stage pretrain
