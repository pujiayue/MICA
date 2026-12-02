#!/usr/bin/env bash
set -euo pipefail

ROOT="${MICA_CODE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME="${MICA_RUNTIME_ROOT:-/new_disk1/jiayue_pu_data}"

export HF_HOME="${HF_HOME:-$RUNTIME/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$RUNTIME/cache/xdg}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUNTIME/cache/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$RUNTIME/cache/uv}"
export TORCH_HOME="${TORCH_HOME:-$RUNTIME/cache/torch}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$RUNTIME/cache/vllm}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$RUNTIME/cache/python-bytecode}"
export MICA_DATASET_DOCKER_HOST="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"

mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" \
  "$TORCH_HOME" "$VLLM_CACHE_ROOT" "$PYTHONPYCACHEPREFIX" \
  "$RUNTIME/mica_runtime_cache/logs" "$RUNTIME/mica_monitoring"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)." >&2
  exit 1
fi

cd "$ROOT"
uv sync --extra dev
printf 'Environment ready at %s\n' "$ROOT"
printf 'Runtime/cache root: %s\n' "$RUNTIME"
