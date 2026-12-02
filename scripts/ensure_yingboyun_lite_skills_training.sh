#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_lite_skills_training}"
SUPERVISOR="$REPO_ROOT/scripts/supervise_yingboyun_lite_skills_training.sh"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
LOCK_FILE="$ROOT/ensure.lock"
PID_FILE="$ROOT/ensure.pid"
LOG="$ROOT/ensure.log"

mkdir -p "$ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another Lite skills-training ensure loop owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"
trap 'rm -f "$PID_FILE"; exit 0' TERM INT EXIT

field() {
  sed -n "s/^$2=//p" "$1" 2>/dev/null | head -1
}

pid_alive() {
  [[ "${1:-}" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null
}

while true; do
  state="$(field "$ROOT/supervisor.status" state)"
  supervisor_pid="$(cat "$ROOT/supervisor.pid" 2>/dev/null || true)"
  if [[ "$state" != complete && "$state" != blocked ]] && ! pid_alive "$supervisor_pid"; then
    printf '[%s] restarting post-eval skills supervisor previous_state=%s previous_pid=%s\n' \
      "$(date -Is)" "${state:-missing}" "${supervisor_pid:-missing}" >> "$LOG"
    nohup setsid "$SUPERVISOR" >> "$LOG" 2>&1 </dev/null &
  fi
  sleep "$INTERVAL_SECONDS"
done
