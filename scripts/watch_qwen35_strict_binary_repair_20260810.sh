#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
OUT="/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
mkdir -p "$OUT/logs"

trap 'exit 0' TERM INT
while true; do
  # One worker per remote A6000; four workers overloaded the shared Docker
  # daemon and lowered effective generation throughput.
  for worker in 0 1; do
    if ! pgrep -af "run_qwen35_9b_baseline_worker_20260801.sh $worker" >/dev/null; then
      nohup bash "$PROJECT/scripts/run_qwen35_9b_baseline_worker_20260801.sh" "$worker" \
        >>"$OUT/logs/worker${worker}.repair_watchdog.log" 2>&1 </dev/null &
      printf '[%s] restarted worker=%s pid=%s\n' "$(date -Is)" "$worker" "$!" \
        >>"$OUT/logs/strict_binary_repair_watchdog.log"
    fi
  done
  sleep 300
done
