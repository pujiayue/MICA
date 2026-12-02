#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
PORT="${PORT:-8010}"
API_KEY="${API_KEY:-token-mica}"
MODEL_PATH="${MODEL_PATH:-/new_disk4/jiayue_pu/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/995ad96eacd98c81ed38be0c5b274b04031597b0}"
VLLM_BIN="${VLLM_BIN:-/new_disk4/jiayue_pu/ZZL/vllm_servers/Qwen3.5-4B/.venv/bin/vllm}"

export CUDA_VISIBLE_DEVICES

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --served-model-name Qwen3.6-35B-A3B \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml

