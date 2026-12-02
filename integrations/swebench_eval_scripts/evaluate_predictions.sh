#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <predictions.jsonl> <run_id> [max_workers]" >&2
  exit 2
fi

PREDICTIONS_PATH="$1"
RUN_ID="$2"
MAX_WORKERS="${3:-4}"
if [[ -n "${OPENHANDS_SWEBENCH_DATASET_NAME:-}" ]]; then
  DATASET_NAME="$OPENHANDS_SWEBENCH_DATASET_NAME"
elif [[ "${OPENHANDS_SWEBENCH_BENCHMARK:-lite}" == "verified" ]]; then
  DATASET_NAME="mica_project/data/swebench_verified_tasks.json"
else
  DATASET_NAME="SWE-bench/SWE-bench_Lite"
fi
REPORT_DIR="${OPENHANDS_SWEBENCH_REPORT_DIR:-openhands_swebench_lite/runs/reports}"

cd /new_disk1/jiayue_pu_data/code_ready

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1
if [[ -z "${DOCKER_HOST:-}" || "${DOCKER_HOST}" != unix://* || ! -S "${DOCKER_HOST#unix://}" ]]; then
  export DOCKER_HOST=unix:///tmp/xdg-run-1016/docker.sock
  export XDG_RUNTIME_DIR=/tmp/xdg-run-1016
else
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$(dirname "${DOCKER_HOST#unix://}")}"
fi

exec mica_project/.venv/bin/python -m swebench.harness.run_evaluation \
  --dataset_name "$DATASET_NAME" \
  --split test \
  --predictions_path "$PREDICTIONS_PATH" \
  --max_workers "$MAX_WORKERS" \
  --timeout 1800 \
  --run_id "$RUN_ID" \
  --namespace none \
  --cache_level instance \
  --clean false \
  --report_dir "$REPORT_DIR"
