#!/usr/bin/env bash
set -u

BASE="${BASE:-/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915}"
PY="${PY:-/usr/bin/python3}"
MERGER="${MERGER:-/root/MICA/code_ready/scripts/merge_gptoss20b_l1_llmjudge_shards.py}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
DIR="$BASE/l1_llmjudge_merged"
ATTEMPT_LOG="$DIR/.merge_attempt.log"

mkdir -p "$DIR"
printf '%s\n' "$$" > "$DIR/merge_supervisor.pid"
trap 'rm -f "$DIR/merge_supervisor.pid"; exit 0' TERM INT
trap 'rm -f "$DIR/merge_supervisor.pid"' EXIT

while ! "$PY" "$MERGER" > "$ATTEMPT_LOG" 2>&1; do
  sleep "$INTERVAL_SECONDS"
done
mv "$ATTEMPT_LOG" "$DIR/merge.log"
