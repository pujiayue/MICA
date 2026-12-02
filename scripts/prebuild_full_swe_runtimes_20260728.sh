#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
QUEUE_ROOT="/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728"
SHARD_ROOT="$QUEUE_ROOT/shards"
LOG_ROOT="$QUEUE_ROOT/logs/runtime_prebuild"
DOCKER_SOCKET="unix:///tmp/xdg-run-1016-datasets/docker.sock"
LANE="${1:?lane 0, 1, or 2 is required}"
# Keep three independent lanes but only one Docker build in each lane.  This
# leaves enough daemon/network capacity for the three live evaluation queues.
MAX_WORKERS="${PREBUILD_WORKERS_PER_LANE:-1}"
LOG="$LOG_ROOT/lane${LANE}.log"
STATUS="$LOG_ROOT/lane${LANE}.status"

mkdir -p "$LOG_ROOT"
export DOCKER_HOST="$DOCKER_SOCKET"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export OPENHANDS_SUPPRESS_BANNER=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

run_dataset() {
  local phase="$1"
  local dataset="$2"
  local select_file="$3"
  local rc=0

  printf '[%s] START phase=%s lane=%s select=%s workers=%s\n' \
    "$(date -Is)" "$phase" "$LANE" "$select_file" "$MAX_WORKERS" |
    tee -a "$LOG"

  (
    cd "$BENCH"
    ionice -c3 nice -n19 "$BENCH/.venv/bin/python" \
      -m benchmarks.swebench.build_images \
      --dataset "$dataset" \
      --split test \
      --image ghcr.io/openhands/eval-agent-server \
      --target source-minimal \
      --max-workers "$MAX_WORKERS" \
      --max-retries 2 \
      --select "$select_file"
  ) >>"$LOG" 2>&1 || rc=$?

  printf '[%s] DONE phase=%s lane=%s rc=%s\n' \
    "$(date -Is)" "$phase" "$LANE" "$rc" | tee -a "$LOG"
  return "$rc"
}

verified_rc=0
lite_rc=0
run_dataset \
  verified \
  princeton-nlp/SWE-bench_Verified \
  "$SHARD_ROOT/verified.worker${LANE}.txt" || verified_rc=$?
run_dataset \
  lite \
  princeton-nlp/SWE-bench_Lite \
  "$SHARD_ROOT/lite.worker${LANE}.txt" || lite_rc=$?

printf 'finished_at=%s\nverified_rc=%s\nlite_rc=%s\n' \
  "$(date -Is)" "$verified_rc" "$lite_rc" >"$STATUS"

if (( verified_rc != 0 || lite_rc != 0 )); then
  exit 1
fi
