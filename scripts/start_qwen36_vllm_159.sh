#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

VLLM_ENV="${VLLM_ENV:-/new_disk/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env}"
MODEL_PATH="${MODEL_PATH:-/new_disk/jiayue_pu/models/Qwen3.6-35B-A3B}"
PORT="${PORT:-8010}"

exec "$VLLM_ENV/bin/python-glibc" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --api-key token-mica \
  --served-model-name Qwen3.6-35B-A3B \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --disable-custom-all-reduce
