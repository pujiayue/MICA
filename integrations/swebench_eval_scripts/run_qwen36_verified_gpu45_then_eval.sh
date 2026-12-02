#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; echo "[error] line=$LINENO rc=$rc at=$(date -Is)" | tee -a "${LOG_DIR:-/tmp/qwen36_verified_gpu45_pipeline_error.log}" >&2; exit $rc' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENHANDS_SWEBENCH_BENCHMARK=verified
export OPENHANDS_CONFIG="${OPENHANDS_CONFIG:-$ROOT/openhands_swebench_lite/config/openhands_qwen36_local_8012.toml}"

RUN_ID="${RUN_ID:-qwen36_verified_gpu45_$(date +%Y%m%d_%H%M%S)}"
QUEUE="${QUEUE:-$ROOT/openhands_swebench_verified/runs/queues/swebench_verified_500_queue.jsonl}"
MAX_ITERATIONS="${MAX_ITERATIONS:-500}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"

PREDICTIONS="${PREDICTIONS:-$ROOT/openhands_swebench_verified/runs/predictions/qwen36_openhands_verified_${RUN_ID}.jsonl}"
LOG_DIR="${LOG_DIR:-$ROOT/openhands_swebench_verified/runs/pipeline_logs/$RUN_ID}"
RESULT_DIR="${RESULT_DIR:-$ROOT/openhands_swebench_verified/runs/baseline_results/$RUN_ID}"
export OPENHANDS_SWEBENCH_REPORT_DIR="${OPENHANDS_SWEBENCH_REPORT_DIR:-$ROOT/openhands_swebench_verified/runs/reports}"

mkdir -p "$LOG_DIR" "$RESULT_DIR" "$(dirname "$PREDICTIONS")" "$OPENHANDS_SWEBENCH_REPORT_DIR"

export DOCKER_HOST="${DOCKER_HOST:-unix:///tmp/xdg-run-1016/docker.sock}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/xdg-run-1016}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1

{
  echo "run_id=$RUN_ID"
  echo "model=Qwen3.6-35B-A3B"
  echo "base_url=http://127.0.0.1:8012/v1"
  echo "queue=$QUEUE"
  echo "predictions=$PREDICTIONS"
  echo "log_dir=$LOG_DIR"
  echo "result_dir=$RESULT_DIR"
  echo "openhands_config=$OPENHANDS_CONFIG"
  echo "started_at=$(date -Is)"
} | tee "$LOG_DIR/pipeline.log"

echo "[stage] qwen36_generation $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
RUN_ID="$RUN_ID" \
QUEUE="$QUEUE" \
OUTPUT="$PREDICTIONS" \
LOG_DIR="$LOG_DIR/queue" \
MAX_ITERATIONS="$MAX_ITERATIONS" \
PYTHON="$ROOT/agent_safety/OpenHands/.venv/bin/python" \
"$ROOT/openhands_swebench_lite/scripts/run_qwen36_officialdocker_queue.sh" \
  > "$LOG_DIR/generation.log" 2>&1

echo "[stage] swebench_evaluation $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
"$ROOT/openhands_swebench_lite/scripts/evaluate_predictions.sh" \
  "$PREDICTIONS" \
  "$RUN_ID" \
  "$EVAL_WORKERS" \
  > "$LOG_DIR/evaluation.log" 2>&1

echo "finished_at=$(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
