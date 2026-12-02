#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
SELECT="$ROOT/openhands_swebench_lite/config/swebench_lite_test_299_generation_recovery_235_20260720.txt"
OUT_DIR="$ROOT/openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery"
NOTE="qwen36_baseline_pre_ca_rewind_299_generation_recovery_235_20260720_r2"
LOG_DIR="$OUT_DIR/logs"
LOG="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-sdk/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-sdk"
export NO_PROXY=localhost,127.0.0.1
export OPENHANDS_SUPPRESS_BANNER=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

{
  echo "started_at=$(date -Is)"
  echo "root=$ROOT"
  echo "select=$SELECT"
  echo "output_dir=$OUT_DIR"
  echo "note=$NOTE"
  echo "docker_host=$DOCKER_HOST"
  echo "select_count=$(wc -l < "$SELECT")"
} | tee -a "$LOG"

cd "$BENCH"
.venv/bin/python -m benchmarks.swebench.run_infer .llm_config/qwen36_local_mica_docker.json \
  --dataset princeton-nlp/SWE-bench_Lite \
  --split test \
  --workspace docker \
  --max-iterations 300 \
  --num-workers 1 \
  --note "$NOTE" \
  --output-dir "$OUT_DIR" \
  --n-critic-runs 1 \
  --critic finish_with_patch \
  --select "$SELECT" \
  --max-retries 2 \
  2>&1 | tee -a "$LOG"

echo "finished_at=$(date -Is)" | tee -a "$LOG"
