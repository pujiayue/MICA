#!/usr/bin/env bash
set -euo pipefail

GLIBC_DIR="${GLIBC_DIR:-/new_disk/jiayue_pu/runtime/glibc-2.39/lib}"
VLLM_ENV="${VLLM_ENV:-/new_disk/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env}"

exec "$GLIBC_DIR/ld-linux-x86-64.so.2" \
  --argv0 "$0" \
  --library-path "$GLIBC_DIR:$VLLM_ENV/lib" \
  "$VLLM_ENV/bin/python3.11" "$@"
