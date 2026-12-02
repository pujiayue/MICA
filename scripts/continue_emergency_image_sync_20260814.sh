#!/usr/bin/env bash
set -uo pipefail

WARMUP_PID="${1:-}"
ROOT="/new_disk1/jiayue_pu_data"
LOG="$ROOT/mica_monitoring/emergency_image_sync_20260814.log"
SCRIPT="/new_disk1/jiayue_pu_data/code_ready/scripts/sync_queue_images_to_emergency_docker_20260814.py"

if [[ -n "$WARMUP_PID" ]]; then
  while kill -0 "$WARMUP_PID" 2>/dev/null; do sleep 30; done
fi

exec nice -n 15 ionice -c3 python "$SCRIPT" --min-free-gib 500 \
  "$ROOT/mica_fullset_methods_20260810/qwen36_35b_a3b/agenttracer/swe_verified/remaining.txt" \
  "$ROOT/mica_fullset_methods_20260810/qwen36_35b_a3b/llm_judge/swe_verified/remaining.txt" \
  "$ROOT/mica_fullset_methods_20260810/qwen36_35b_a3b/mica_l1/swe_verified/remaining.txt" \
  "$ROOT/mica_fullset_methods_20260810/qwen36_35b_a3b/mica_l2/swe_verified/remaining.txt" \
  "$ROOT/qwen35_9b_full_baseline_20260801/records/verified/worker0/remaining_once.txt" \
  "$ROOT/qwen35_9b_full_baseline_20260801/records/verified/worker1/remaining_once.txt" \
  >>"$LOG" 2>&1
