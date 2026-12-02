#!/usr/bin/env bash
set -euo pipefail

MICA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MICA_REPO_ROOT

# The locked SciPy/OpenHands environment is CPython 3.12-only.  Resolve the
# interpreter once and make every canonical shell entry point use it instead
# of whichever version a host exposes as `python3`.
export MICA_PYTHON="${MICA_PYTHON:-python3.12}"
if ! command -v "$MICA_PYTHON" >/dev/null 2>&1; then
  printf 'CPython 3.12 is required; set MICA_PYTHON to its executable.\n' >&2
  return 12 2>/dev/null || exit 12
fi
if [[ "$($MICA_PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != "3.12" ]]; then
  printf 'MICA_PYTHON must resolve to CPython 3.12.\n' >&2
  return 12 2>/dev/null || exit 12
fi

resolve_repo_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$MICA_REPO_ROOT" "$1" ;;
  esac
}

export MICA_RUNTIME_ROOT="$(resolve_repo_path "${MICA_RUNTIME_ROOT:-runtime}")"
export MICA_DATA_ROOT="$(resolve_repo_path "${MICA_DATA_ROOT:-runtime/data}")"
export MICA_MODEL_ROOT="$(resolve_repo_path "${MICA_MODEL_ROOT:-runtime/models}")"
export MICA_OUTPUT_ROOT="$(resolve_repo_path "${MICA_OUTPUT_ROOT:-runtime/outputs}")"
export MICA_CACHE_ROOT="$(resolve_repo_path "${MICA_CACHE_ROOT:-runtime/cache}")"
export MICA_LOG_ROOT="$(resolve_repo_path "${MICA_LOG_ROOT:-runtime/logs}")"

mkdir -p "$MICA_DATA_ROOT" "$MICA_MODEL_ROOT" "$MICA_OUTPUT_ROOT" \
  "$MICA_CACHE_ROOT" "$MICA_LOG_ROOT"

export HF_HOME="$MICA_CACHE_ROOT/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export UV_CACHE_DIR="$MICA_CACHE_ROOT/uv"
export XDG_CACHE_HOME="$MICA_CACHE_ROOT/xdg"
export PIP_CACHE_DIR="$MICA_CACHE_ROOT/pip"
export TORCH_HOME="$MICA_CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$MICA_CACHE_ROOT/triton"
export VLLM_CACHE_ROOT="$MICA_CACHE_ROOT/vllm"
export PYTHONPYCACHEPREFIX="$MICA_CACHE_ROOT/python-bytecode"
export MICA_VLLM_HOOK_PATH="$MICA_REPO_ROOT/third_party/vLLM-Hook"
export PYTHONPATH="$MICA_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${MICA_DOCKER_HOST:-}" ]]; then export DOCKER_HOST="$MICA_DOCKER_HOST"; fi
export DOCKER_CLIENT_TIMEOUT="${DOCKER_CLIENT_TIMEOUT:-900}"
export COMPOSE_HTTP_TIMEOUT="${COMPOSE_HTTP_TIMEOUT:-900}"
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
