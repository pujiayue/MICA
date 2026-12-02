#!/usr/bin/env bash
set -euo pipefail

ROOT=/new_disk4/jiayue_pu/MICA
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
RUNNER="$ROOT/code_ready/scripts/qwen35_4b_verified_skills_l1_pipeline_20260920.py"
STATE=/new_disk1/jiayue_pu_data/mica_new_verified_mini_matrix_20260920/qwen35_4b

mkdir -p "$STATE"
[[ ! -e "$STATE/PAUSE" && ! -e "$STATE/.complete" ]] || exit 0
exec 8>"$STATE/ensure.lock"
flock -n 8 || exit 0
if pgrep -f "^$PY -u $RUNNER$" >/dev/null; then
  exit 0
fi
setsid "$PY" -u "$RUNNER" >>"$STATE/supervisor.log" 2>&1 </dev/null 8>&- &
printf '%s restarted_pid=%s\n' "$(date -Is)" "$!" >>"$STATE/ensure.log"
