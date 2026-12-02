#!/usr/bin/env bash
set -uo pipefail

# Guard the paired L1 runners against model-issued terminal commands with an
# accidentally huge seconds-valued timeout.  Completed result rows are never
# touched; the per-arm supervisor resumes the interrupted in-flight case.

ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-30}"
SILENCE_LIMIT_SECONDS="${SILENCE_LIMIT_SECONDS:-180}"
MODE="${1:---daemon}"
PID_FILE="$ROOT/hang_watchdog.pid"
EVENTS="$ROOT/hang_watchdog.events.tsv"
LOCK_FILE="$ROOT/hang_watchdog.lock"
LAUNCHER_NAME="launch_gptoss20b_paired_feedback_arms.sh"

mkdir -p "$ROOT"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0

latest_line() {
  local pattern="$1" file="$2"
  awk -v pattern="$pattern" '$0 ~ pattern { line=NR } END { print line+0 }' "$file"
}

launcher_pid_for() {
  local arm="$1"
  case "$arm" in
    l1_agentracer|l1_llmjudge)
      pgrep -f "^bash scripts/${LAUNCHER_NAME} ${arm}$" | head -1 || true
      ;;
    l1_llmjudge_lane0)
      pgrep -f '^bash scripts/launch_gptoss20b_l1_llmjudge_shard.sh 0$' | head -1 || true
      ;;
    l1_llmjudge_lane1)
      pgrep -f '^bash scripts/launch_gptoss20b_l1_llmjudge_shard.sh 1$' | head -1 || true
      ;;
    l1_agentracer_retry_lane0)
      pgrep -f '^bash scripts/launch_gptoss20b_l1_agentracer_empty_retry_shard.sh 0$' | head -1 || true
      ;;
    l1_agentracer_retry_lane1)
      pgrep -f '^bash scripts/launch_gptoss20b_l1_agentracer_empty_retry_shard.sh 1$' | head -1 || true
      ;;
  esac
}

log_file_for() {
  local arm="$1"
  case "$arm" in
    l1_llmjudge_lane0)
      printf '%s\n' "$ROOT/l1_llmjudge_shards/lane0/worker.log"
      ;;
    l1_llmjudge_lane1)
      printf '%s\n' "$ROOT/l1_llmjudge_shards/lane1/worker.log"
      ;;
    l1_agentracer_retry_lane0)
      printf '%s\n' "$ROOT/l1_agentracer_empty_patch_retry/attempt1/lane0/worker.log"
      ;;
    l1_agentracer_retry_lane1)
      printf '%s\n' "$ROOT/l1_agentracer_empty_patch_retry/attempt1/lane1/worker.log"
      ;;
    *)
      printf '%s\n' "$ROOT/$arm/worker.log"
      ;;
  esac
}

cleanup_deleted_terminal_sessions() {
  local arm="$1" launcher worker child command cwd pgid cleaned=0
  launcher="$(launcher_pid_for "$arm")"
  [[ -n "$launcher" ]] || return 0
  worker="$(pgrep -P "$launcher" -f '^mica_worker_' | head -1 || true)"
  [[ -n "$worker" ]] || return 0

  while IFS= read -r child; do
    [[ "$child" =~ ^[0-9]+$ ]] || continue
    command="$(cat "/proc/$child/comm" 2>/dev/null || true)"
    cwd="$(readlink "/proc/$child/cwd" 2>/dev/null || true)"
    [[ "$command" == "bash" && "$cwd" == *" (deleted)" ]] || continue
    pgid="$(ps -o pgid= -p "$child" 2>/dev/null | tr -d ' ')"
    [[ -n "$pgid" ]] && kill -KILL -- "-$pgid" 2>/dev/null || true
    cleaned=$((cleaned + 1))
  done < <(pgrep -P "$worker" || true)

  if (( cleaned > 0 )); then
    printf '%s\t%s\t%s\t%s\n' \
      "$(date -Is)" "$arm" "$worker" \
      "cleaned_deleted_terminal_sessions=$cleaned" >> "$EVENTS"
  fi
}

stop_stuck_worker() {
  local arm="$1" log_file="$2" age="$3"
  local launcher worker child pgid
  launcher="$(launcher_pid_for "$arm")"
  [[ -n "$launcher" ]] || return 0
  worker="$(pgrep -P "$launcher" -f '^mica_worker_' | head -1 || true)"
  [[ -n "$worker" ]] || return 0

  printf '%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$arm" "$worker" \
    "overdue_explicit_terminal_timeout; silence_seconds=$age" >> "$EVENTS"

  # Terminal sessions use their own process groups.  End them before ending
  # the orchestrator so an unmatched quote cannot survive as an orphaned PTY.
  while IFS= read -r child; do
    [[ "$child" =~ ^[0-9]+$ ]] || continue
    pgid="$(ps -o pgid= -p "$child" 2>/dev/null | tr -d ' ')"
    [[ -n "$pgid" ]] && kill -TERM -- "-$pgid" 2>/dev/null || true
  done < <(pgrep -P "$worker" || true)
  kill -TERM "$worker" 2>/dev/null || true

  printf '%s repaired %s: stopped worker %s after %ss of silence\n' \
    "$(date -Is)" "$arm" "$worker" "$age"
}

audit_once() {
  local arm log_file action_line completion_line mtime now age
  for arm in l1_agentracer l1_llmjudge \
      l1_llmjudge_lane0 l1_llmjudge_lane1 \
      l1_agentracer_retry_lane0 l1_agentracer_retry_lane1; do
    cleanup_deleted_terminal_sessions "$arm"
    log_file="$(log_file_for "$arm")"
    [[ -s "$log_file" ]] || continue

    action_line="$(latest_line '^Agent Action' "$log_file")"
    completion_line="$(latest_line '^(Observation|Agent Error|     [^ ])' "$log_file")"
    (( action_line > completion_line )) || continue

    # Four or more digits distinguishes accidental values such as 10000 from
    # ordinary targeted-test timeouts.  The silence test prevents intervention
    # while the command is still producing output.
    tail -n "+$action_line" "$log_file" | \
      grep -Eq '^\$ .+\[timeout: [0-9]{4,}([.][0-9]+)?s\]$' || continue

    mtime="$(stat -c %Y "$log_file" 2>/dev/null || printf '0')"
    now="$(date +%s)"
    age=$((now - mtime))
    (( age >= SILENCE_LIMIT_SECONDS )) || continue
    stop_stuck_worker "$arm" "$log_file" "$age"
  done
}

if [[ "$MODE" == "--once" ]]; then
  audit_once
  exit 0
fi

printf '%s\n' "$$" > "$PID_FILE"
while true; do
  audit_once
  sleep "$INTERVAL_SECONDS"
done
