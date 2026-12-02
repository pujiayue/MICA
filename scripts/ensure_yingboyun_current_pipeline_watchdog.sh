#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/root/MICA/code_ready}"
ROOT="${WATCH_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/watchdog}"
WATCHER="$CODE/scripts/watch_yingboyun_qwen35_4b_mica_single_gpu.sh"
PID_FILE="$ROOT/watchdog.pid"
LOCK_FILE="$ROOT/ensure.lock"
LAUNCH_LOG="$ROOT/launch.log"

mkdir -p "$ROOT"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0

pid="$(cat "$PID_FILE" 2>/dev/null || true)"
if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *watch_yingboyun_qwen35_4b_mica_single_gpu.sh* ]] && exit 0
fi

rm -f "$PID_FILE"
nohup setsid env WATCH_INTERVAL="${WATCH_INTERVAL:-60}" "$WATCHER" \
  >>"$LAUNCH_LOG" 2>&1 </dev/null &
sleep 2
pid="$(cat "$PID_FILE" 2>/dev/null || true)"
[[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
