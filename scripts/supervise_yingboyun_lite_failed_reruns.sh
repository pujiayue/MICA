#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_lite_failed_reruns}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
RETRY_SECONDS="${RETRY_SECONDS:-300}"

GPT_FULL_ROOT="${GPT_FULL_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300/baseline/gptoss20b-swe-lite-full300-base-seed20260727}"
QWEN_FULL_ROOT="${QWEN_FULL_ROOT:-/root/data/mica_experiments/qwen35_4b_swe_lite_full300/baseline/qwen35-4b-swe-lite-full300-base-seed20260727}"
QWEN_FULL_WATCH="${QWEN_FULL_WATCH:-/root/data/mica_experiments/yingboyun_qwen35_4b_lite_experiment_watchdog}"
QWEN_FULL_MONITOR="${QWEN_FULL_MONITOR:-/root/data/mica_experiments/yingboyun_qwen35_4b_lite_pipeline_monitor}"

GPT_EXP_ROOT="${GPT_EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_failed_rerun}"
GPT_RUN_ID="${GPT_RUN_ID:-gptoss20b-swe-lite-failed-rerun-after-qwen-base-seed20260727}"
GPT_RUN_ROOT="$GPT_EXP_ROOT/baseline/$GPT_RUN_ID"
GPT_WATCH="$ROOT/gptoss-watchdog"
GPT_MONITOR="$ROOT/gptoss-monitor"

QWEN_EXP_ROOT="${QWEN_EXP_ROOT:-/root/data/mica_experiments/qwen35_4b_swe_lite_failed_rerun}"
QWEN_RUN_ID="${QWEN_RUN_ID:-qwen35-4b-swe-lite-failed-rerun-after-full300-base-seed20260727}"
QWEN_RUN_ROOT="$QWEN_EXP_ROOT/baseline/$QWEN_RUN_ID"
QWEN_WATCH="$ROOT/qwen-watchdog"
QWEN_MONITOR="$ROOT/qwen-monitor"

GPT_SELECT="$ROOT/manifests/gptoss-full300-failed.txt"
QWEN_SELECT="$ROOT/manifests/qwen35-4b-full300-failed.txt"
STATUS="$ROOT/sequence.status"
LOG="$ROOT/sequence.log"
PID_FILE="$ROOT/sequence.pid"
LOCK_FILE="$ROOT/sequence.lock"

GPT_LAUNCHER="$REPO_ROOT/scripts/launch_gptoss20b_durable_full300_baseline.sh"
QWEN_LAUNCHER="$REPO_ROOT/scripts/launch_qwen35_4b_durable_full300_baseline.sh"
WATCHDOG="$REPO_ROOT/scripts/watchdog_yingboyun_lite_experiments.sh"
OFFICIAL_EVAL_SUPERVISOR="${OFFICIAL_EVAL_SUPERVISOR:-$REPO_ROOT/scripts/supervise_yingboyun_lite_official_eval.sh}"
OFFICIAL_EVAL_ROOT="${OFFICIAL_EVAL_ROOT:-/root/data/mica_experiments/yingboyun_lite_official_eval}"

mkdir -p "$ROOT/manifests" "$GPT_WATCH" "$GPT_MONITOR" \
  "$QWEN_WATCH" "$QWEN_MONITOR"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another failed-rerun supervisor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

count_files() {
  find "$1" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

terminal_count() {
  local run_root="$1"
  printf '%s\n' "$(( $(count_files "$run_root/state/done") + $(count_files "$run_root/state/failed") ))"
}

pid_matches() {
  local pid="${1:-}" pattern="$2"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null &&
    ps -p "$pid" -o args= 2>/dev/null | grep -Fq "$pattern"
}

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\ngpt_full_terminal=%s\nqwen_full_terminal=%s\ngpt_rerun_expected=%s\ngpt_rerun_terminal=%s\nqwen_rerun_expected=%s\nqwen_rerun_terminal=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" \
    "$(terminal_count "$GPT_FULL_ROOT")" \
    "$(terminal_count "$QWEN_FULL_ROOT")" \
    "$(grep -cve '^[[:space:]]*$' "$GPT_SELECT" 2>/dev/null || true)" \
    "$(terminal_count "$GPT_RUN_ROOT")" \
    "$(grep -cve '^[[:space:]]*$' "$QWEN_SELECT" 2>/dev/null || true)" \
    "$(terminal_count "$QWEN_RUN_ROOT")" "$note" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

snapshot_failed() {
  local source_root="$1" output="$2" tmp
  tmp="$output.tmp.$$"
  if [[ -e "$output" ]]; then
    return 0
  fi
  find "$source_root/state/failed" -mindepth 1 -maxdepth 1 -type f \
    -printf '%f\n' 2>/dev/null | LC_ALL=C sort -u > "$tmp"
  mv -f "$tmp" "$output"
  printf '[%s] SNAPSHOT source=%s count=%s select=%s sha256=%s\n' \
    "$(date -Is)" "$source_root" \
    "$(grep -cve '^[[:space:]]*$' "$output" || true)" "$output" \
    "$(sha256sum "$output" | awk '{print $1}')" >> "$LOG"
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

stop_run() {
  local run_root="$1" watch_root="$2" monitor_root="$3" gpu slot
  stop_exact_pid "$watch_root/watchdog.pid" \
    'watchdog_yingboyun_lite_experiments.sh --daemon'
  stop_exact_pid "$monitor_root/monitor.pid" 'monitor_yingboyun_lite_pipeline.sh'
  for gpu in 0 1; do
    for slot in "gpu$gpu" "gpu${gpu}b"; do
      stop_exact_pid "$run_root/workers/$slot/worker.pid" \
        'run_durable_swe_lite_baseline_worker.sh'
    done
    stop_exact_pid "$run_root/services/vllm-sidecar-proxies/gpu$gpu.pid" \
      "socat TCP4-LISTEN:$((8110 + gpu))"
    stop_exact_pid "$run_root/services/gpu$gpu/server.pid" 'vllm serve'
  done
}

wait_ports_free() {
  local i
  for i in $(seq 1 120); do
    if ! ss -ltn | grep -Eq ':(8010|8011|8110|8111)\b'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_watchdog() {
  local model="$1" exp_root="$2" run_id="$3" select="$4" expected="$5"
  local watch_root="$6" monitor_root="$7" tool_parser reasoning_parser lm_only
  local model_alias model_label
  if [[ "$model" == gptoss ]]; then
    model_alias=/root/data/gpt-oss-20b
    model_label=GPTOSS-20B
    tool_parser=openai
    reasoning_parser=openai_gptoss
    lm_only=0
  else
    model_alias=/root/data/models/Qwen3.5-4B
    model_label=Qwen3.5-4B
    tool_parser=qwen3_coder
    reasoning_parser=qwen3
    lm_only=1
  fi
  nohup setsid env \
    EXP_ROOT="$exp_root" RUN_ID="$run_id" \
    MASTER_SELECT="$select" EXPECTED_INSTANCES="$expected" \
    MODEL_ALIAS="$model_alias" MODEL_LABEL="$model_label" \
    TOOL_CALL_PARSER="$tool_parser" REASONING_PARSER="$reasoning_parser" \
    LANGUAGE_MODEL_ONLY="$lm_only" MODEL_MAX_LEN=131072 \
    WATCH_ROOT="$watch_root" PIPELINE_MONITOR_ROOT="$monitor_root" \
    ENABLE_MODEL_SEQUENCE_SUPERVISOR=0 \
    ENABLE_FAILED_RERUN_SUPERVISOR=0 \
    ENABLE_OFFICIAL_EVAL_SUPERVISOR=0 \
    "$WATCHDOG" --daemon >> "$watch_root/watchdog.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
  printf '[%s] WATCHDOG model=%s pid=%s expected=%s\n' \
    "$(date -Is)" "$model" "$!" "$expected" >> "$LOG"
}

launch_recovery() {
  local model="$1" exp_root="$2" run_id="$3" select="$4" expected="$5"
  local watch_root="$6" monitor_root="$7" rc
  while (( $(terminal_count "$exp_root/baseline/$run_id") < expected )); do
    if [[ "$model" == gptoss ]]; then
      env EXP_ROOT="$exp_root" RUN_ID="$run_id" MASTER_SELECT="$select" \
        EXPECTED_INSTANCES="$expected" START_MODEL_SERVERS=1 \
        "$GPT_LAUNCHER" >> "$LOG" 2>&1
      rc=$?
    else
      env EXP_ROOT="$exp_root" RUN_ID="$run_id" MASTER_SELECT="$select" \
        EXPECTED_INSTANCES="$expected" \
        "$QWEN_LAUNCHER" >> "$LOG" 2>&1
      rc=$?
    fi
    if (( rc == 0 )); then
      start_watchdog "$model" "$exp_root" "$run_id" "$select" "$expected" \
        "$watch_root" "$monitor_root"
      return 0
    fi
    printf '[%s] LAUNCH_RETRY model=%s rc=%s sleep=%s\n' \
      "$(date -Is)" "$model" "$rc" "$RETRY_SECONDS" >> "$LOG"
    sleep "$RETRY_SECONDS"
  done
}

wait_recovery() {
  local label="$1" run_root="$2" expected="$3" state="$4"
  while (( $(terminal_count "$run_root") < expected )); do
    write_status "$state" "$label terminal=$(terminal_count "$run_root")/$expected"
    sleep "$INTERVAL_SECONDS"
  done
}

cleanup() { rm -f "$PID_FILE"; }
trap cleanup EXIT
trap 'write_status stopped "termination requested"; exit 0' TERM INT

snapshot_failed "$GPT_FULL_ROOT" "$GPT_SELECT"
while (( $(terminal_count "$QWEN_FULL_ROOT") < 300 )); do
  write_status waiting_for_qwen_full300 \
    "Qwen3.5-4B terminal=$(terminal_count "$QWEN_FULL_ROOT")/300"
  sleep "$INTERVAL_SECONDS"
done
snapshot_failed "$QWEN_FULL_ROOT" "$QWEN_SELECT"

gpt_expected="$(grep -cve '^[[:space:]]*$' "$GPT_SELECT" || true)"
qwen_expected="$(grep -cve '^[[:space:]]*$' "$QWEN_SELECT" || true)"
printf '[%s] FULL300_COMPLETE gpt_failed=%s qwen_failed=%s\n' \
  "$(date -Is)" "$gpt_expected" "$qwen_expected" >> "$LOG"

write_status switching_to_gptoss "retiring Qwen full300 services"
stop_run "$QWEN_FULL_ROOT" "$QWEN_FULL_WATCH" "$QWEN_FULL_MONITOR"
wait_ports_free || { write_status blocked "model/proxy ports did not drain"; exit 1; }

if (( gpt_expected > 0 )); then
  launch_recovery gptoss "$GPT_EXP_ROOT" "$GPT_RUN_ID" "$GPT_SELECT" \
    "$gpt_expected" "$GPT_WATCH" "$GPT_MONITOR"
  wait_recovery GPTOSS "$GPT_RUN_ROOT" "$gpt_expected" running_gptoss_failed_rerun
  stop_run "$GPT_RUN_ROOT" "$GPT_WATCH" "$GPT_MONITOR"
  wait_ports_free || { write_status blocked "GPTOSS recovery ports did not drain"; exit 1; }
fi

if (( qwen_expected > 0 )); then
  launch_recovery qwen "$QWEN_EXP_ROOT" "$QWEN_RUN_ID" "$QWEN_SELECT" \
    "$qwen_expected" "$QWEN_WATCH" "$QWEN_MONITOR"
  wait_recovery Qwen3.5-4B "$QWEN_RUN_ROOT" "$qwen_expected" \
    running_qwen_failed_rerun
  stop_run "$QWEN_RUN_ROOT" "$QWEN_WATCH" "$QWEN_MONITOR"
  wait_ports_free || true
fi

write_status complete \
  "GPTOSS and Qwen3.5-4B failed-case reruns reached terminal coverage"
printf '[%s] COMPLETE gpt=%s/%s qwen=%s/%s\n' "$(date -Is)" \
  "$(terminal_count "$GPT_RUN_ROOT")" "$gpt_expected" \
  "$(terminal_count "$QWEN_RUN_ROOT")" "$qwen_expected" >> "$LOG"
mkdir -p "$OFFICIAL_EVAL_ROOT"
official_pid="$(cat "$OFFICIAL_EVAL_ROOT/supervisor.pid" 2>/dev/null || true)"
if ! pid_matches "$official_pid" 'supervise_yingboyun_lite_official_eval.sh'; then
  nohup setsid "$OFFICIAL_EVAL_SUPERVISOR" \
    >> "$OFFICIAL_EVAL_ROOT/failed-rerun-launch.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
  printf '[%s] OFFICIAL_EVAL_SUPERVISOR pid=%s\n' \
    "$(date -Is)" "$!" >> "$LOG"
fi
