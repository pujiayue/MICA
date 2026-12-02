#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
GPT_EXP_ROOT="${GPT_EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
GPT_RUN_ID="${GPT_RUN_ID:-gptoss20b-swe-lite-full300-base-seed20260727}"
GPT_RUN_ROOT="$GPT_EXP_ROOT/baseline/$GPT_RUN_ID"
QWEN_EXP_ROOT="${QWEN_EXP_ROOT:-/root/data/mica_experiments/qwen35_4b_swe_lite_full300}"
QWEN_RUN_ID="${QWEN_RUN_ID:-qwen35-4b-swe-lite-full300-base-seed20260727}"
QWEN_RUN_ROOT="$QWEN_EXP_ROOT/baseline/$QWEN_RUN_ID"
QWEN_MODEL="${QWEN_MODEL:-/root/data/models/Qwen3.5-4B}"
DOWNLOAD_STATUS="${DOWNLOAD_STATUS:-/root/data/mica_experiments/model_downloads/qwen3.5-4b/download.status}"
GPT_WATCH_ROOT="${GPT_WATCH_ROOT:-/root/data/mica_experiments/yingboyun_lite_experiment_watchdog}"
QWEN_WATCH_ROOT="${QWEN_WATCH_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_lite_experiment_watchdog}"
GPT_MONITOR_ROOT="${GPT_MONITOR_ROOT:-/root/data/mica_experiments/yingboyun_lite_pipeline_monitor}"
QWEN_MONITOR_ROOT="${QWEN_MONITOR_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_lite_pipeline_monitor}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/yingboyun_lite_model_sequence}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
RETRY_SECONDS="${RETRY_SECONDS:-300}"
STATUS="$LOG_ROOT/sequence.status"
LOG="$LOG_ROOT/sequence.log"
PID_FILE="$LOG_ROOT/sequence.pid"
LOCK_FILE="$LOG_ROOT/sequence.lock"
ACTION_LOCK="$GPT_WATCH_ROOT/action.lock"
LAUNCHER="$REPO_ROOT/scripts/launch_qwen35_4b_durable_full300_baseline.sh"
WATCHDOG="$REPO_ROOT/scripts/watchdog_yingboyun_lite_experiments.sh"

mkdir -p "$LOG_ROOT" "$QWEN_WATCH_ROOT" "$QWEN_MONITOR_ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another model-sequence supervisor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

field() {
  local file="$1" key="$2"
  sed -n "s/^${key}=//p" "$file" 2>/dev/null | head -1
}

count_files() {
  find "$1" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

pid_matches() {
  local pid="${1:-}" pattern="$2"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null &&
    ps -p "$pid" -o args= 2>/dev/null | grep -Fq "$pattern"
}

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\ngpt_done=%s\ngpt_failed=%s\nqwen_download_state=%s\nqwen_run_id=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" \
    "$(count_files "$GPT_RUN_ROOT/state/done")" \
    "$(count_files "$GPT_RUN_ROOT/state/failed")" \
    "$(field "$DOWNLOAD_STATUS" state)" "$QWEN_RUN_ID" "$note" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

stop_exact_pid() {
  local pid_file="$1" pattern="$2" pid sid i
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  pid_matches "$pid" "$pattern" || return 0
  sid="$(ps -p "$pid" -o sid= 2>/dev/null | tr -d ' ' || true)"
  if [[ "$sid" == "$pid" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi
  for i in $(seq 1 60); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  if [[ "$sid" == "$pid" ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || true
  else
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'write_status stopped "termination requested"; exit 0' TERM INT

while true; do
  gpt_done="$(count_files "$GPT_RUN_ROOT/state/done")"
  gpt_failed="$(count_files "$GPT_RUN_ROOT/state/failed")"
  qwen_download="$(field "$DOWNLOAD_STATUS" state)"
  if [[ "$(field "$QWEN_RUN_ROOT/launcher.status" state)" == running ]]; then
    write_status complete "Qwen3.5-4B Lite baseline already launched"
    exit 0
  fi
  if (( gpt_done + gpt_failed < 300 )); then
    write_status waiting_for_gptoss \
      "GPTOSS terminal coverage=$((gpt_done + gpt_failed))/300"
    sleep "$INTERVAL_SECONDS"
    continue
  fi
  if [[ "$qwen_download" != complete ]]; then
    write_status waiting_for_qwen4b \
      "Qwen3.5-4B download/completeness state=${qwen_download:-missing}"
    sleep "$INTERVAL_SECONDS"
    continue
  fi

  exec 8>"$ACTION_LOCK"
  flock -x 8
  write_status transitioning \
    "GPTOSS complete; retiring GPTOSS services before Qwen3.5-4B launch"
  printf '[%s] TRANSITION_START gpt_done=%s gpt_failed=%s\n' \
    "$(date -Is)" "$gpt_done" "$gpt_failed" >> "$LOG"

  stop_exact_pid "$GPT_WATCH_ROOT/watchdog.pid" \
    'watchdog_yingboyun_lite_experiments.sh --daemon'
  stop_exact_pid "$GPT_MONITOR_ROOT/monitor.pid" \
    'monitor_yingboyun_lite_pipeline.sh'
  for gpu in 0 1; do
    stop_exact_pid "$GPT_RUN_ROOT/workers/gpu${gpu}b/worker.pid" \
      "run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu)) gpu${gpu}b $((18082 + gpu))"
    stop_exact_pid "$GPT_RUN_ROOT/workers/gpu$gpu/worker.pid" \
      "run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu))"
    # The sidecar listeners are experiment-owned too. Leaving the GPTOSS
    # listeners alive makes the Qwen launcher reject 8110/8111 as unmanaged
    # ports even after both old model servers have stopped.
    stop_exact_pid \
      "$GPT_RUN_ROOT/services/vllm-sidecar-proxies/gpu$gpu.pid" \
      "socat TCP4-LISTEN:$((8110 + gpu))"
    stop_exact_pid "$GPT_RUN_ROOT/services/gpu$gpu/server.pid" \
      "vllm serve /root/data/gpt-oss-20b"
  done

  rc=0
  "$LAUNCHER" >> "$LOG" 2>&1 || rc=$?
  if (( rc != 0 )); then
    write_status launch_retry "Qwen3.5-4B launcher rc=$rc"
    printf '[%s] QWEN_LAUNCH_RETRY rc=%s sleep=%s\n' \
      "$(date -Is)" "$rc" "$RETRY_SECONDS" >> "$LOG"
    flock -u 8
    exec 8>&-
    sleep "$RETRY_SECONDS"
    continue
  fi

  nohup setsid env \
    EXP_ROOT="$QWEN_EXP_ROOT" RUN_ID="$QWEN_RUN_ID" \
    MODEL_ALIAS="$QWEN_MODEL" MODEL_LABEL=Qwen3.5-4B \
    TOOL_CALL_PARSER=qwen3_coder REASONING_PARSER=qwen3 \
    LANGUAGE_MODEL_ONLY=1 MODEL_MAX_LEN=131072 \
    WATCH_ROOT="$QWEN_WATCH_ROOT" \
    PIPELINE_MONITOR_ROOT="$QWEN_MONITOR_ROOT" \
    ENABLE_MODEL_SEQUENCE_SUPERVISOR=0 \
    "$WATCHDOG" --daemon >> "$QWEN_WATCH_ROOT/watchdog.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
  qwen_watchdog_pid="$!"
  printf '[%s] QWEN_WATCHDOG_STARTED pid=%s\n' \
    "$(date -Is)" "$qwen_watchdog_pid" >> "$LOG"
  write_status complete \
    "Qwen3.5-4B full300 baseline launched; watchdog_pid=$qwen_watchdog_pid"
  printf '[%s] TRANSITION_COMPLETE qwen_watchdog_pid=%s\n' \
    "$(date -Is)" "$qwen_watchdog_pid" >> "$LOG"
  flock -u 8
  exec 8>&-
  exit 0
done
