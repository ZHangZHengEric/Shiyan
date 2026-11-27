#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash scripts/serve_vllm.sh CHECKPOINT GPU_INDEX_OR_UUID [VLLM_ARGS...]" >&2
  exit 2
fi
checkpoint=$(cd -- "$1" && pwd -P)
gpu=$2
shift 2
[[ -f "$checkpoint/config.json" && -f "$checkpoint/tokenizer.json" ]] || {
  echo "Expected an exported model and tokenizer in $checkpoint" >&2
  exit 2
}

exec docker run --rm \
  --gpus "device=$gpu" --shm-size=1g \
  -p "127.0.0.1:${PORT:-8000}:8000" \
  --mount "type=bind,source=$checkpoint,target=/model,readonly" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  vllm/vllm-openai:v0.32.0 /model \
  --served-model-name shiyan --model-impl transformers --dtype bfloat16 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.15}" \
  --max-num-seqs 4 "$@"
