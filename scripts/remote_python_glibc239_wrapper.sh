#!/usr/bin/env bash
set -euo pipefail

# node159 runs an older system glibc.  Keep argv[0] pointed at this wrapper so
# Python subprocesses launched through sys.executable also re-enter the custom
# glibc runtime instead of falling back to the system dynamic loader.
WRAPPER="/new_disk/jiayue_pu/runtime/python3.11-glibc239"
LD="/new_disk/jiayue_pu/runtime/glibc-2.39/lib/ld-linux-x86-64.so.2"
PY="/new_disk/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/python3.11"
LIB="/new_disk/jiayue_pu/runtime/glibc-2.39/lib:/new_disk/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/lib"
BASE="/new_disk/jiayue_pu/miniconda3/envs/qwen36_vllm"
SITE="/new_disk/jiayue_pu/MICA/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/lib/python3.11/site-packages"

# argv[0] deliberately points outside the virtualenv, so make the base stdlib
# and the copied vLLM site-packages explicit.  Descendant Python processes
# inherit these values.
export PYTHONHOME="$BASE"
export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"

exec "$LD" --argv0 "$WRAPPER" --library-path "$LIB" "$PY" "$@"
