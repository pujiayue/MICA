#!/usr/bin/env bash
set -uo pipefail

MODE="${1:---daemon}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-10}"
ZERO_THRESHOLD_SECONDS="${ZERO_THRESHOLD_SECONDS:-180}"
AUDIT_INTERVAL_SECONDS="${AUDIT_INTERVAL_SECONDS:-3600}"
REPAIR_COOLDOWN_SECONDS="${REPAIR_COOLDOWN_SECONDS:-300}"
DIND_UNAVAILABLE_THRESHOLD_SECONDS="${DIND_UNAVAILABLE_THRESHOLD_SECONDS:-20}"
# A model-issued terminal action is an expected CPU-only phase.  Recheck it
# periodically, but do not let a genuinely wedged command hold a case forever.
TERMINAL_ACTION_MAX_SECONDS="${TERMINAL_ACTION_MAX_SECONDS:-1800}"
# Package installation is network-bound in these offline benchmark containers.
# Models frequently pass millisecond-like values (for example 100000) to a
# seconds-valued timeout, so cap this narrower action class at the original
# three-minute inactivity threshold.
INSTALL_ACTION_MAX_SECONDS="${INSTALL_ACTION_MAX_SECONDS:-$ZERO_THRESHOLD_SECONDS}"
# Recursive repository searches should complete quickly on a single SWE case.
# Cap them at the requested three-minute idle threshold while preserving the
# longer allowance for test suites and other legitimate terminal workloads.
SEARCH_ACTION_MAX_SECONDS="${SEARCH_ACTION_MAX_SECONDS:-$ZERO_THRESHOLD_SECONDS}"
# Whole-repository test suites are disproportionate for a single SWE-Lite
# case. Allow targeted tests to use the generic deadline, but stop an explicit
# run_all_tests invocation after ten minutes of no output.
FULL_SUITE_ACTION_MAX_SECONDS="${FULL_SUITE_ACTION_MAX_SECONDS:-600}"
REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-base-seed20260727}"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
MASTER_SELECT="${MASTER_SELECT:-$EXP_ROOT/preparation/select/swe_lite_full300.txt}"
EXPECTED_INSTANCES="${EXPECTED_INSTANCES:-300}"
[[ "$EXPECTED_INSTANCES" =~ ^[1-9][0-9]*$ ]]
LAUNCHER="$REPO_ROOT/scripts/launch_gptoss20b_durable_full300_baseline.sh"
WORKER="$REPO_ROOT/scripts/run_durable_swe_lite_baseline_worker.sh"
PREBUILD="$REPO_ROOT/scripts/supervise_prebuild_loaded_swebench_lite.sh"
PREBUILD_ROOT="/root/data/mica_experiments/swebench_lite_prebuild"
PREBUILD_STATUS="$PREBUILD_ROOT/rolling_supervisor.status"
QWEN_SUPERVISOR="${QWEN_SUPERVISOR:-$REPO_ROOT/scripts/supervise_qwen35_4b_download.sh}"
QWEN_STATUS="${QWEN_STATUS:-/root/data/mica_experiments/model_downloads/qwen3.5-4b/download.status}"
PIPELINE_MONITOR="$REPO_ROOT/scripts/monitor_yingboyun_lite_pipeline.sh"
PIPELINE_MONITOR_ROOT="${PIPELINE_MONITOR_ROOT:-/root/data/mica_experiments/yingboyun_lite_pipeline_monitor}"
MODEL_SEQUENCE_SUPERVISOR="$REPO_ROOT/scripts/supervise_yingboyun_lite_model_sequence.sh"
MODEL_SEQUENCE_ROOT="${MODEL_SEQUENCE_ROOT:-/root/data/mica_experiments/yingboyun_lite_model_sequence}"
ENABLE_MODEL_SEQUENCE_SUPERVISOR="${ENABLE_MODEL_SEQUENCE_SUPERVISOR:-1}"
FAILED_RERUN_SUPERVISOR="${FAILED_RERUN_SUPERVISOR:-$REPO_ROOT/scripts/supervise_yingboyun_lite_failed_reruns.sh}"
FAILED_RERUN_ROOT="${FAILED_RERUN_ROOT:-/root/data/mica_experiments/yingboyun_lite_failed_reruns}"
ENABLE_FAILED_RERUN_SUPERVISOR="${ENABLE_FAILED_RERUN_SUPERVISOR:-1}"
OFFICIAL_EVAL_SUPERVISOR="${OFFICIAL_EVAL_SUPERVISOR:-$REPO_ROOT/scripts/supervise_yingboyun_lite_official_eval.sh}"
OFFICIAL_EVAL_ROOT="${OFFICIAL_EVAL_ROOT:-/root/data/mica_experiments/yingboyun_lite_official_eval}"
ENABLE_OFFICIAL_EVAL_SUPERVISOR="${ENABLE_OFFICIAL_EVAL_SUPERVISOR:-1}"
WATCH_ROOT="${WATCH_ROOT:-/root/data/mica_experiments/yingboyun_lite_experiment_watchdog}"
EVENTS="$WATCH_ROOT/events.tsv"
AUDITS="$WATCH_ROOT/hourly-audits.tsv"
LATEST="$WATCH_ROOT/latest.status"
PID_FILE="$WATCH_ROOT/watchdog.pid"
DIND_STATE="$WATCH_ROOT/dind-daemon.state"
# Generation 2 avoids the legacy lock descriptor inherited by workers that
# were launched before background-child descriptor isolation was added.
LOCK_FILE="$WATCH_ROOT/watchdog-v2.lock"
ACTION_LOCK="$WATCH_ROOT/action.lock"
DOCKER_OPERATION_LOCK="/root/data/mica_experiments/swebench_lite_prebuild/docker-operation.lock"
DOCKER_RUNTIME_LOCK="/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock"
PREBUILD_DEPS_ARCHIVE="/root/data/swebench_lite_official_images/.prebuild_dependencies/openhands_prebuild_dependencies_amd64.tar.gz"
BUILDKIT_FRONTEND_IMAGE="docker/dockerfile:1.7"
MODEL_ALIAS="${MODEL_ALIAS:-/root/data/gpt-oss-20b}"
MODEL_LABEL="${MODEL_LABEL:-GPTOSS-20B}"
MODEL_VENV="${MODEL_VENV:-/root/data/mica_runtime/venvs/vllm-server}"
MODEL_MAX_LEN="${MODEL_MAX_LEN:-131072}"
MODEL_MAX_NUM_SEQS="${MODEL_MAX_NUM_SEQS:-1}"
MODEL_GPU_MEMORY_UTILIZATION="${MODEL_GPU_MEMORY_UTILIZATION:-0.85}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-openai}"
REASONING_PARSER="${REASONING_PARSER:-openai_gptoss}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
# One additional Act lane per GPU overlaps CPU/tool phases with inference from
# another case.  Both lanes still share the same single-sequence vLLM replica,
# so this changes scheduling only, not the frozen model/agent protocol.
EXTRA_LANES_ENABLED="${EXTRA_LANES_ENABLED:-1}"

mkdir -p "$WATCH_ROOT"
if [[ ! -s "$EVENTS" ]]; then
  printf 'timestamp\tlevel\tgpu\tevent\tcase\tdetail\n' > "$EVENTS"
fi

field() {
  local file="$1" key="$2"
  sed -n "s/^${key}=//p" "$file" 2>/dev/null | head -1
}

count_files() {
  find "$1" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

integer_or_zero() {
  [[ "${1:-}" =~ ^[0-9]+$ ]] && printf '%s\n' "$1" || printf '0\n'
}

pid_alive() {
  local pid="${1:-}"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

pid_matches() {
  local pid="${1:-}" pattern="$2"
  pid_alive "$pid" && ps -p "$pid" -o args= 2>/dev/null | grep -Fq "$pattern"
}

event() {
  local level="$1" gpu="$2" kind="$3" case_id="$4" detail="$5"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$level" "$gpu" "$kind" "$case_id" "$detail" >> "$EVENTS"
}

vllm_health() {
  local gpu="$1" port="$((8010 + gpu))"
  curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/health" >/dev/null 2>&1
}

vllm_requests() {
  local gpu="$1" port="$((8010 + gpu))"
  curl -fsS --max-time 4 "http://127.0.0.1:$port/metrics" 2>/dev/null | \
    awk '$0 ~ /^vllm:request_success_total\{/ {total += $2} END {printf "%.0f", total + 0}'
}

proxy_health() {
  local gpu="$1" host_ip
  host_ip="$(cat "$RUN_ROOT/services/vllm-sidecar-proxies/host-ip" 2>/dev/null || true)"
  [[ -n "$host_ip" ]] && curl -fsS --max-time 5 \
    "http://$host_ip:$((8110 + gpu))/health" >/dev/null 2>&1
}

dind_daemon_id() {
  local socket
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || return 1
  DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
    timeout 4 docker info --format '{{.ID}}' 2>/dev/null
}

dind_socket_generation() {
  local socket
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || return 1
  stat -Lc '%d:%i:%Y' "$socket" 2>/dev/null
}

persist_dind_state() {
  local daemon_id="$1" socket_generation="$2" tmp="$DIND_STATE.tmp.$$"
  {
    printf 'updated_at=%s\n' "$(date -Is)"
    printf 'daemon_id=%s\n' "$daemon_id"
    printf 'socket_generation=%s\n' "$socket_generation"
  } > "$tmp"
  mv -f "$tmp" "$DIND_STATE"
}

ensure_dind_runtime_dependencies() {
  local socket rc=0 daemon_id
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" && -s "$PREBUILD_DEPS_ARCHIVE" ]] || return 1
  export DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45
  if docker info >/dev/null 2>&1 && \
     docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  exec 6>"$DOCKER_RUNTIME_LOCK"
  if ! flock -w 5 -x 6; then
    exec 6>&-
    event INFO all dind_dependency_restore_deferred "" \
      "active_buildkit_runtime_holds_shared_lease=1"
    return 1
  fi
  exec 7>"$DOCKER_OPERATION_LOCK"
  flock -x 7
  if ! docker info >/dev/null 2>&1; then
    rc=1
  elif ! docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1; then
    event WARN all dind_dependency_restore "" \
      "image=$BUILDKIT_FRONTEND_IMAGE archive=$PREBUILD_DEPS_ARCHIVE"
    docker load -i "$PREBUILD_DEPS_ARCHIVE" \
      >> "$WATCH_ROOT/dind-dependency-restores.log" 2>&1 || rc=$?
  fi
  if (( rc == 0 )); then
    docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1 || rc=1
  fi
  daemon_id="$(docker info --format '{{.ID}}' 2>/dev/null || true)"
  flock -u 7
  exec 7>&-
  flock -u 6
  exec 6>&-
  if (( rc == 0 )); then
    event INFO all dind_dependency_ready "" \
      "daemon=${daemon_id:-unknown} image=$BUILDKIT_FRONTEND_IMAGE"
  else
    event ERROR all dind_dependency_restore_failed "" \
      "daemon=${daemon_id:-unavailable} image=$BUILDKIT_FRONTEND_IMAGE rc=$rc"
  fi
  return "$rc"
}

worker_status() {
  printf '%s\n' "$RUN_ROOT/workers/gpu$1/worker.status"
}

worker_pid() {
  local gpu="$1" status_pid launch_pid pattern
  pattern="run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu))"
  status_pid="$(field "$(worker_status "$gpu")" pid)"
  launch_pid="$(cat "$RUN_ROOT/workers/gpu$gpu/worker.pid" 2>/dev/null || true)"
  if pid_matches "$status_pid" "$pattern"; then
    printf '%s\n' "$status_pid"
  elif pid_matches "$launch_pid" "$pattern"; then
    # The launcher records this immediately, before the new shell completes
    # protocol checks and atomically publishes worker.status.
    printf '%s\n' "$launch_pid"
  elif [[ -n "$status_pid" ]]; then
    printf '%s\n' "$status_pid"
  else
    printf '%s\n' "$launch_pid"
  fi
}

worker_is_alive() {
  local gpu="$1" pid
  pid="$(worker_pid "$gpu")"
  pid_matches "$pid" "run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu))"
}

current_case() {
  field "$(worker_status "$1")" instance_id
}

extra_worker_slot() {
  printf 'gpu%sb\n' "$1"
}

extra_agent_port() {
  printf '%s\n' "$((18082 + $1))"
}

extra_worker_status() {
  printf '%s\n' "$RUN_ROOT/workers/$(extra_worker_slot "$1")/worker.status"
}

extra_worker_pid() {
  local gpu="$1" slot agent_port status_pid launch_pid pattern
  slot="$(extra_worker_slot "$gpu")"
  agent_port="$(extra_agent_port "$gpu")"
  pattern="run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu)) $slot $agent_port"
  status_pid="$(field "$(extra_worker_status "$gpu")" pid)"
  launch_pid="$(cat "$RUN_ROOT/workers/$slot/worker.pid" 2>/dev/null || true)"
  if pid_matches "$status_pid" "$pattern"; then
    printf '%s\n' "$status_pid"
  elif pid_matches "$launch_pid" "$pattern"; then
    printf '%s\n' "$launch_pid"
  elif [[ -n "$status_pid" ]]; then
    printf '%s\n' "$status_pid"
  else
    printf '%s\n' "$launch_pid"
  fi
}

extra_worker_is_alive() {
  local gpu="$1" pid slot agent_port
  pid="$(extra_worker_pid "$gpu")"
  slot="$(extra_worker_slot "$gpu")"
  agent_port="$(extra_agent_port "$gpu")"
  pid_matches "$pid" \
    "run_durable_swe_lite_baseline_worker.sh $gpu $((8010 + gpu)) $slot $agent_port"
}

extra_current_case() {
  field "$(extra_worker_status "$1")" instance_id
}

extra_current_attempt_root() {
  local gpu="$1" status case_id attempt
  status="$(extra_worker_status "$gpu")"
  case_id="$(field "$status" instance_id)"
  attempt="$(field "$status" attempt)"
  if [[ -n "$case_id" && "$attempt" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "$RUN_ROOT/cases/$case_id/attempt-$attempt"
  fi
}

extra_current_instance_output_log() {
  local gpu="$1" attempt_root case_id
  attempt_root="$(extra_current_attempt_root "$gpu")"
  case_id="$(extra_current_case "$gpu")"
  [[ -n "$attempt_root" && -n "$case_id" ]] || return 1
  find "$attempt_root" -type f -name "instance_${case_id}.output.log" \
    -print -quit 2>/dev/null
}

current_attempt_root() {
  local gpu="$1" status case_id attempt
  status="$(worker_status "$gpu")"
  case_id="$(field "$status" instance_id)"
  attempt="$(field "$status" attempt)"
  if [[ -n "$case_id" && "$attempt" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "$RUN_ROOT/cases/$case_id/attempt-$attempt"
  fi
}

current_instance_log() {
  local gpu="$1" attempt_root case_id
  attempt_root="$(current_attempt_root "$gpu")"
  case_id="$(current_case "$gpu")"
  [[ -n "$attempt_root" && -n "$case_id" ]] || return 1
  find "$attempt_root" -type f -name "instance_${case_id}.log" -print -quit 2>/dev/null
}

current_instance_output_log() {
  local gpu="$1" attempt_root case_id
  attempt_root="$(current_attempt_root "$gpu")"
  case_id="$(current_case "$gpu")"
  [[ -n "$attempt_root" && -n "$case_id" ]] || return 1
  find "$attempt_root" -type f -name "instance_${case_id}.output.log" \
    -print -quit 2>/dev/null
}

classify_terminal_log() {
  local log_file="$1" action_line result_line error_line mtime now age
  local action_class=terminal action_max="$TERMINAL_ACTION_MAX_SECONDS"
  [[ -s "$log_file" ]] || return 1
  action_line="$(awk \
    '/^Agent Action/ && $0 !~ /\(Not Executed\)/ {line=NR} END {print line+0}' \
    "$log_file")"
  result_line="$(awk '/^Result:/ {line=NR} END {print line+0}' "$log_file")"
  error_line="$(awk '/^Agent Error/ {line=NR} END {print line+0}' "$log_file")"
  (( action_line > result_line && action_line > error_line )) || return 1
  tail -n "+$action_line" "$log_file" | \
    grep -qE '^Summary: terminal:|^\$ .+\[timeout: [0-9.]+s\]$' || return 1
  if tail -n "+$action_line" "$log_file" | grep -qE \
      '^\$ ([^ ]+/)?(pip|pip3|uv pip|python[0-9.]* -m pip|conda) install '; then
    action_class=package_install
    action_max="$INSTALL_ACTION_MAX_SECONDS"
  elif tail -n "+$action_line" "$log_file" | grep -qE \
      '^\$ (([^ ]+/)?(grep|rg|find) )(.*[[:space:]])?(-R|-r|\.\.|/workspace)([[:space:]]|$)'; then
    action_class=recursive_search
    action_max="$SEARCH_ACTION_MAX_SECONDS"
  elif tail -n "+$action_line" "$log_file" | grep -qE \
      'runtests\.run_all_tests\(\)|python[0-9.]* -m (pytest|unittest)([[:space:]]+-[^[:space:]]+)*[[:space:]]*$'; then
    action_class=full_test_suite
    action_max="$FULL_SUITE_ACTION_MAX_SECONDS"
  fi
  mtime="$(stat -c %Y "$log_file" 2>/dev/null || printf '0')"
  now="$(date +%s)"
  age="$((now - mtime))"
  if (( age < action_max )); then
    printf 'terminal_action_overdue=0; class=%s; age_seconds=%s; max_seconds=%s; output_log=%s\n' \
      "$action_class" "$age" "$action_max" "$log_file"
  else
    printf 'terminal_action_overdue=1; class=%s; age_seconds=%s; max_seconds=%s; output_log=%s\n' \
      "$action_class" "$age" "$action_max" "$log_file"
  fi
}

inflight_terminal_action() {
  local gpu="$1" log_file
  log_file="$(current_instance_output_log "$gpu" 2>/dev/null || true)"
  classify_terminal_log "$log_file"
}

inflight_extra_terminal_action() {
  local gpu="$1" log_file
  log_file="$(extra_current_instance_output_log "$gpu" 2>/dev/null || true)"
  classify_terminal_log "$log_file"
}

descendant_run_pid() {
  local root="$1" depth parent child args
  local -a frontier next
  frontier=("$root")
  for depth in 1 2 3 4 5; do
    next=()
    for parent in "${frontier[@]}"; do
      while IFS= read -r child; do
        [[ "$child" =~ ^[0-9]+$ ]] || continue
        args="$(ps -p "$child" -o args= 2>/dev/null || true)"
        if [[ "$args" == *"benchmarks.swebench.run_infer"* ]]; then
          printf '%s\n' "$child"
          return 0
        fi
        next+=("$child")
      done < <(pgrep -P "$parent" 2>/dev/null || true)
    done
    ((${#next[@]} > 0)) || break
    frontier=("${next[@]}")
  done
  return 1
}

tail_has_agent_connection_failure() {
  local gpu="$1" log_file refused
  log_file="$(current_instance_log "$gpu" 2>/dev/null || true)"
  [[ -s "$log_file" ]] || return 1
  refused="$(tail -n 80 "$log_file" | grep -c 'Connection refused' || true)"
  # Ten consecutive refusals in the last 80 polling lines cannot be a normal
  # tool/test phase. The three-minute GPU/request gate in the caller provides
  # the time qualification; BuildKit EOF is common but not required because
  # an agent-server process may also exit cleanly after another infra fault.
  (( refused >= 10 ))
}

stale_agent_conversation() {
  local gpu="$1" buildkit_log runtime_ip runtime_port conversation payload
  buildkit_log="$(find "$RUN_ROOT/workers/gpu$gpu/logs/buildkit" -type f \
    -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
  [[ -s "$buildkit_log" ]] || return 1
  runtime_ip="$(sed -nE \
    's/.*BUILDKIT_RUNTIME_IPS=([0-9]+(\.[0-9]+){3}).*/\1/p' \
    "$buildkit_log" | tail -1)"
  conversation="$(grep -oE '/api/conversations/[0-9a-f-]{36}' \
    "$buildkit_log" | tail -1 | awk -F/ '{print $4}')"
  [[ -n "$runtime_ip" && -n "$conversation" ]] || return 1
  runtime_port="$((18080 + gpu))"
  payload="$(curl -fsS --max-time 5 \
    "http://$runtime_ip:$runtime_port/api/conversations/$conversation" 2>/dev/null || true)"
  [[ -n "$payload" ]] || return 1
  python3 -c '
import datetime
import json
import sys

threshold = int(sys.argv[1])
conversation_id = sys.argv[2]
data = json.load(sys.stdin)
status = data.get("execution_status")
if status not in {"running", "idle"}:
    raise SystemExit(1)
updated_raw = data.get("updated_at")
if not updated_raw:
    raise SystemExit(1)
updated = datetime.datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
age = (datetime.datetime.now(datetime.timezone.utc) - updated).total_seconds()
if age < threshold:
    raise SystemExit(1)
responses = len(
    data.get("stats", {})
    .get("usage_to_metrics", {})
    .get("default", {})
    .get("response_latencies", [])
)
print(
    f"conversation={conversation_id}; status={status}; responses={responses}; "
    f"stale_seconds={int(age)}; updated_at={updated_raw}"
)
' "$ZERO_THRESHOLD_SECONDS" "$conversation" <<< "$payload"
}

write_infra_marker() {
  local gpu="$1" reason="$2" attempt_root
  attempt_root="$(current_attempt_root "$gpu")"
  [[ -n "$attempt_root" ]] || return 1
  {
    printf 'detected_at=%s\n' "$(date -Is)"
    printf 'gpu=%s\nreason=%s\n' "$gpu" "$reason"
    printf 'policy=retry_without_consuming_case_failure_budget\n'
  } > "$attempt_root/watchdog-infra-retry.status.tmp"
  mv -f "$attempt_root/watchdog-infra-retry.status.tmp" \
    "$attempt_root/watchdog-infra-retry.status"
}

restart_stuck_attempt() {
  local gpu="$1" reason="$2" preserve_budget="${3:-1}" case_id pid run_pid i attempt_root
  case_id="$(current_case "$gpu")"
  pid="$(worker_pid "$gpu")"
  run_pid="$(descendant_run_pid "$pid" 2>/dev/null || true)"
  if [[ -z "$run_pid" ]]; then
    event ERROR "$gpu" repair_skipped "$case_id" \
      "reason=$reason; run_infer descendant not found"
    return 1
  fi
  if (( preserve_budget == 1 )); then
    write_infra_marker "$gpu" "$reason" || return 1
  else
    attempt_root="$(current_attempt_root "$gpu")"
    [[ -n "$attempt_root" ]] || return 1
    {
      printf 'detected_at=%s\n' "$(date -Is)"
      printf 'gpu=%s\nreason=%s\n' "$gpu" "$reason"
      printf 'policy=count_as_agent_case_failure\n'
    } > "$attempt_root/watchdog-agent-stall.status.tmp"
    mv -f "$attempt_root/watchdog-agent-stall.status.tmp" \
      "$attempt_root/watchdog-agent-stall.status"
  fi
  event WARN "$gpu" attempt_restart "$case_id" \
    "reason=$reason; run_pid=$run_pid; failure_budget_preserved=$preserve_budget"
  kill -TERM "$run_pid" 2>/dev/null || true
  for i in $(seq 1 30); do
    pid_alive "$run_pid" || break
    sleep 1
  done
  if pid_alive "$run_pid"; then
    kill -KILL "$run_pid" 2>/dev/null || true
    event WARN "$gpu" attempt_force_kill "$case_id" "run_pid=$run_pid"
  fi
  (( preserve_budget == 1 )) || return 0
  # Reload the durable worker after an infrastructure-level attempt abort.
  # Besides picking up worker fixes, a fresh shell gives the canceled BuildKit
  # session time to release its workspace snapshot before the retry begins.
  if pid_alive "$pid"; then
    event WARN "$gpu" worker_reload_after_infra_retry "$case_id" \
      "worker_pid=$pid; reason=$reason"
    kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 20); do
      pid_alive "$pid" || break
      sleep 1
    done
  fi
  start_missing_workers || true
}

restart_extra_stuck_attempt() {
  local gpu="$1" reason="$2" preserve_budget="${3:-0}"
  local slot case_id pid run_pid i attempt_root marker
  slot="$(extra_worker_slot "$gpu")"
  case_id="$(extra_current_case "$gpu")"
  pid="$(extra_worker_pid "$gpu")"
  run_pid="$(descendant_run_pid "$pid" 2>/dev/null || true)"
  if [[ -z "$run_pid" ]]; then
    event ERROR "$slot" repair_skipped "$case_id" \
      "reason=$reason; run_infer descendant not found"
    return 1
  fi
  attempt_root="$(extra_current_attempt_root "$gpu")"
  [[ -n "$attempt_root" ]] || return 1
  if (( preserve_budget == 1 )); then
    marker="$attempt_root/watchdog-infra-retry.status"
    {
      printf 'detected_at=%s\n' "$(date -Is)"
      printf 'gpu=%s\nworker_slot=%s\nreason=%s\n' "$gpu" "$slot" "$reason"
      printf 'policy=retry_without_consuming_case_failure_budget\n'
    } > "$marker.tmp"
  else
    marker="$attempt_root/watchdog-agent-stall.status"
    {
      printf 'detected_at=%s\n' "$(date -Is)"
      printf 'gpu=%s\nworker_slot=%s\nreason=%s\n' "$gpu" "$slot" "$reason"
      printf 'policy=count_as_agent_case_failure\n'
    } > "$marker.tmp"
  fi
  mv -f "$marker.tmp" "$marker"
  event WARN "$slot" attempt_restart "$case_id" \
    "reason=$reason; run_pid=$run_pid; failure_budget_preserved=$preserve_budget"
  kill -TERM "$run_pid" 2>/dev/null || true
  for i in $(seq 1 30); do
    pid_alive "$run_pid" || break
    sleep 1
  done
  if pid_alive "$run_pid"; then
    kill -KILL "$run_pid" 2>/dev/null || true
    event WARN "$slot" attempt_force_kill "$case_id" "run_pid=$run_pid"
  fi
  (( preserve_budget == 1 )) || return 0
  if pid_alive "$pid"; then
    event WARN "$slot" worker_reload_after_infra_retry "$case_id" \
      "worker_pid=$pid; reason=$reason"
    kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 20); do
      pid_alive "$pid" || break
      sleep 1
    done
  fi
  start_missing_workers || true
}

recover_active_attempts_after_dind_fault() {
  local reason="$1" gpu
  for gpu in 0 1; do
    if [[ "$(field "$(worker_status "$gpu")" state)" == running ]]; then
      restart_stuck_attempt "$gpu" "$reason" || true
    fi
    if [[ "$EXTRA_LANES_ENABLED" == 1 ]] && \
       [[ "$(field "$(extra_worker_status "$gpu")" state)" == running ]]; then
      restart_extra_stuck_attempt "$gpu" "$reason" 1 || true
    fi
  done
}

restart_model() {
  local gpu="$1" port="$((8010 + gpu))" pid_file old_pid new_pid i
  local -a model_args
  pid_file="$RUN_ROOT/services/gpu$gpu/server.pid"
  old_pid="$(cat "$pid_file" 2>/dev/null || true)"
  if pid_alive "$old_pid"; then
    event ERROR "$gpu" model_restart "$(current_case "$gpu")" \
      "unhealthy_pid=$old_pid; port=$port"
    kill -TERM "$old_pid" 2>/dev/null || true
    for i in $(seq 1 60); do
      pid_alive "$old_pid" || break
      sleep 1
    done
    pid_alive "$old_pid" && kill -KILL "$old_pid" 2>/dev/null || true
  else
    event ERROR "$gpu" model_start "$(current_case "$gpu")" \
      "missing_service; port=$port"
  fi
  {
    printf '\n[%s] watchdog starting exact %s replica on gpu%s port%s\n' \
      "$(date -Is)" "$MODEL_LABEL" "$gpu" "$port"
  } >> "$RUN_ROOT/services/gpu$gpu/server.log"
  model_args=(
    serve "$MODEL_ALIAS"
    --enable-auto-tool-choice
    --tool-call-parser "$TOOL_CALL_PARSER"
    --host 127.0.0.1
    --port "$port"
    --api-key token-mica
    --max-model-len "$MODEL_MAX_LEN"
    --served-model-name "$MODEL_ALIAS"
    --reasoning-parser "$REASONING_PARSER"
    --gpu-memory-utilization "$MODEL_GPU_MEMORY_UTILIZATION"
    --max-num-seqs "$MODEL_MAX_NUM_SEQS"
    --seed 20260727
  )
  if [[ "$LANGUAGE_MODEL_ONLY" == 1 ]]; then
    model_args+=(--language-model-only)
  fi
  nohup setsid env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    HF_HOME="$EXP_ROOT/runtime/cache/huggingface" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LD_LIBRARY_PATH=/root/data/mica_runtime/conda/mica-py312/lib \
    PATH="$MODEL_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$MODEL_VENV/bin/vllm" "${model_args[@]}" \
      >> "$RUN_ROOT/services/gpu$gpu/server.log" 2>&1 </dev/null \
      6>&- 7>&- 8>&- 9>&- &
  new_pid="$!"
  printf '%s\n' "$new_pid" > "$pid_file"
  for i in $(seq 1 180); do
    if vllm_health "$gpu"; then
      event INFO "$gpu" model_ready "$(current_case "$gpu")" \
        "pid=$new_pid; port=$port"
      return 0
    fi
    pid_alive "$new_pid" || break
    sleep 5
  done
  event ERROR "$gpu" model_restart_failed "$(current_case "$gpu")" \
    "pid=$new_pid; port=$port"
  return 1
}

start_missing_workers() {
  local gpu worker_root new_pid done_count failed_count slot agent_port
  done_count="$(count_files "$RUN_ROOT/state/done")"
  failed_count="$(count_files "$RUN_ROOT/state/failed")"
  (( done_count + failed_count < EXPECTED_INSTANCES )) || return 0
  for gpu in 0 1; do
    worker_is_alive "$gpu" && continue
    worker_root="$RUN_ROOT/workers/gpu$gpu"
    mkdir -p "$worker_root"
    event WARN "$gpu" worker_start "" \
      "port=$((8010 + gpu)); max_iterations=500; canonical_protocol_validation=per_case"
    nohup setsid env \
      REPO_ROOT="$REPO_ROOT" \
      EXP_ROOT="$EXP_ROOT" \
      RUN_ID="$RUN_ID" \
      MODEL_ALIAS="$MODEL_ALIAS" \
      MODEL_LABEL="$MODEL_LABEL" \
      LLM_MODEL="openai/$MODEL_ALIAS" \
      MAX_ITERATIONS=500 \
      MASTER_SELECT="$MASTER_SELECT" \
      EXPECTED_INSTANCES="$EXPECTED_INSTANCES" \
      "$WORKER" "$gpu" "$((8010 + gpu))" \
      > "$worker_root/worker.log" 2>&1 </dev/null \
      6>&- 7>&- 8>&- 9>&- &
    new_pid="$!"
    printf '%s\n' "$new_pid" > "$worker_root/worker.pid"
    event INFO "$gpu" worker_started "" "pid=$new_pid"
  done

  [[ "$EXTRA_LANES_ENABLED" == 1 ]] || return 0
  for gpu in 0 1; do
    extra_worker_is_alive "$gpu" && continue
    slot="$(extra_worker_slot "$gpu")"
    agent_port="$(extra_agent_port "$gpu")"
    worker_root="$RUN_ROOT/workers/$slot"
    mkdir -p "$worker_root"
    event WARN "$slot" extra_worker_start "" \
      "gpu=$gpu; model_port=$((8010 + gpu)); agent_port=$agent_port; max_iterations=500"
    nohup setsid env \
      REPO_ROOT="$REPO_ROOT" \
      EXP_ROOT="$EXP_ROOT" \
      RUN_ID="$RUN_ID" \
      MODEL_ALIAS="$MODEL_ALIAS" \
      MODEL_LABEL="$MODEL_LABEL" \
      LLM_MODEL="openai/$MODEL_ALIAS" \
      MAX_ITERATIONS=500 \
      MASTER_SELECT="$MASTER_SELECT" \
      EXPECTED_INSTANCES="$EXPECTED_INSTANCES" \
      EXPECTED_RUNTIME_WORKERS=4 \
      "$WORKER" "$gpu" "$((8010 + gpu))" "$slot" "$agent_port" \
      > "$worker_root/worker.log" 2>&1 </dev/null \
      6>&- 7>&- 8>&- 9>&- &
    new_pid="$!"
    printf '%s\n' "$new_pid" > "$worker_root/worker.pid"
    event INFO "$slot" extra_worker_started "" \
      "pid=$new_pid; gpu=$gpu; agent_port=$agent_port"
  done
}

repair_runtime_plumbing() {
  local host_ip gpu source_port proxy_port pid_file log_file old_pid i
  host_ip="$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -1)"
  [[ -n "$host_ip" ]] || return 1
  command -v socat >/dev/null || return 1
  mkdir -p "$RUN_ROOT/services/vllm-sidecar-proxies"
  printf '%s\n' "$host_ip" > "$RUN_ROOT/services/vllm-sidecar-proxies/host-ip"
  event WARN all runtime_plumbing_repair "" "repairing sidecar proxies"
  for gpu in 0 1; do
    proxy_health "$gpu" && continue
    source_port="$((8010 + gpu))"
    proxy_port="$((8110 + gpu))"
    pid_file="$RUN_ROOT/services/vllm-sidecar-proxies/gpu$gpu.pid"
    log_file="$RUN_ROOT/services/vllm-sidecar-proxies/gpu$gpu.log"
    old_pid="$(cat "$pid_file" 2>/dev/null || true)"
    if pid_matches "$old_pid" "TCP4-LISTEN:$proxy_port"; then
      kill -TERM "$old_pid" 2>/dev/null || true
      sleep 1
    fi
    if ss -ltn "sport = :$proxy_port" | tail -n +2 | grep -q .; then
      event ERROR "$gpu" proxy_repair_failed "" \
        "port=$proxy_port occupied_by_unmanaged_process"
      continue
    fi
    nohup setsid socat \
      "TCP4-LISTEN:$proxy_port,bind=$host_ip,reuseaddr,fork" \
      "TCP4:127.0.0.1:$source_port" \
      > "$log_file" 2>&1 </dev/null 6>&- 7>&- 8>&- 9>&- &
    printf '%s\n' "$!" > "$pid_file"
    for i in $(seq 1 30); do
      proxy_health "$gpu" && break
      sleep 1
    done
    if proxy_health "$gpu"; then
      event INFO "$gpu" proxy_ready "" "port=$proxy_port"
    else
      event ERROR "$gpu" proxy_repair_failed "" "port=$proxy_port"
    fi
  done
  start_missing_workers || true
}

start_prebuild_if_missing() {
  local durable pid
  durable="$(integer_or_zero "$(field "$PREBUILD_STATUS" durable_prebuilt)")"
  (( durable < 300 )) || return 0
  pid="$(field "$PREBUILD_STATUS" pid)"
  if pid_matches "$pid" 'supervise_prebuild_loaded_swebench_lite.sh'; then
    return 0
  fi
  event WARN all prebuild_start "" \
    "durable=$durable/300; batch=4; workers=1"
  (
    cd "$REPO_ROOT" || exit 1
    nohup setsid env BATCH_SIZE=4 PREBUILD_WORKERS=1 \
      PRUNE_DURABLE_LOADED=0 PRUNE_SELECTED_AFTER_ARCHIVE=0 \
      PRUNE_BUILD_CACHE=0 \
      "$PREBUILD" >> "$PREBUILD_ROOT/watchdog-launch.log" 2>&1 </dev/null \
      6>&- 7>&- 8>&- 9>&- &
    printf '%s\n' "$!" > "$WATCH_ROOT/prebuild-launched.pid"
  )
}

start_qwen_download_if_missing() {
  local shards pid
  shards="$(field "$QWEN_STATUS" shards)"
  [[ "$shards" == "2/2" ]] && return 0
  pid="$(field "$QWEN_STATUS" pid)"
  if pid_matches "$pid" 'supervise_qwen35_4b_download.sh'; then
    return 0
  fi
  event WARN all qwen_download_start "" "shards=${shards:-unknown}"
  nohup setsid "$QWEN_SUPERVISOR" \
    >> /root/data/mica_experiments/model_downloads/qwen3.5-4b/watchdog-launch.log \
    2>&1 </dev/null 6>&- 7>&- 8>&- 9>&- &
}

start_model_sequence_if_missing() {
  local pid state
  [[ "$ENABLE_MODEL_SEQUENCE_SUPERVISOR" == 1 ]] || return 0
  state="$(field "$MODEL_SEQUENCE_ROOT/sequence.status" state)"
  [[ "$state" == complete ]] && return 0
  pid="$(cat "$MODEL_SEQUENCE_ROOT/sequence.pid" 2>/dev/null || true)"
  if pid_matches "$pid" 'supervise_yingboyun_lite_model_sequence.sh'; then
    return 0
  fi
  mkdir -p "$MODEL_SEQUENCE_ROOT"
  event WARN all model_sequence_start "" \
    "target=Qwen3.5-4B; gate=GPTOSS_terminal_coverage_300"
  nohup setsid "$MODEL_SEQUENCE_SUPERVISOR" \
    >> "$MODEL_SEQUENCE_ROOT/watchdog-launch.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
}

start_failed_rerun_sequence_if_missing() {
  local pid state
  [[ "$ENABLE_FAILED_RERUN_SUPERVISOR" == 1 ]] || return 0
  state="$(field "$FAILED_RERUN_ROOT/sequence.status" state)"
  [[ "$state" == complete ]] && return 0
  pid="$(cat "$FAILED_RERUN_ROOT/sequence.pid" 2>/dev/null || true)"
  if pid_matches "$pid" 'supervise_yingboyun_lite_failed_reruns.sh'; then
    return 0
  fi
  mkdir -p "$FAILED_RERUN_ROOT"
  event WARN all failed_rerun_sequence_start "" \
    "gate=Qwen3.5-4B_full300; order=GPTOSS_failed_then_Qwen_failed"
  nohup setsid "$FAILED_RERUN_SUPERVISOR" \
    >> "$FAILED_RERUN_ROOT/watchdog-launch.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
}

start_official_eval_if_missing() {
  local pid state
  [[ "$ENABLE_OFFICIAL_EVAL_SUPERVISOR" == 1 ]] || return 0
  state="$(field "$OFFICIAL_EVAL_ROOT/supervisor.status" state)"
  [[ "$state" == complete || "$state" == complete_with_eval_errors ]] && return 0
  pid="$(cat "$OFFICIAL_EVAL_ROOT/supervisor.pid" 2>/dev/null || true)"
  if pid_matches "$pid" 'supervise_yingboyun_lite_official_eval.sh'; then
    return 0
  fi
  mkdir -p "$OFFICIAL_EVAL_ROOT"
  event WARN all official_eval_supervisor_start "" \
    "gate=failed_rerun_sequence_complete; models=GPTOSS-20B,Qwen3.5-4B"
  nohup setsid "$OFFICIAL_EVAL_SUPERVISOR" \
    >> "$OFFICIAL_EVAL_ROOT/watchdog-launch.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
}

start_pipeline_monitor_if_missing() {
  local pid
  pid="$(cat "$PIPELINE_MONITOR_ROOT/monitor.pid" 2>/dev/null || true)"
  if pid_matches "$pid" 'monitor_yingboyun_lite_pipeline.sh'; then
    return 0
  fi
  event WARN all metrics_monitor_start "" "interval=30"
  nohup setsid env INTERVAL_SECONDS=30 \
    RUN_ROOT="$RUN_ROOT" DOWNLOAD_STATUS="$QWEN_STATUS" \
    LOG_ROOT="$PIPELINE_MONITOR_ROOT" "$PIPELINE_MONITOR" \
    >> "$PIPELINE_MONITOR_ROOT/watchdog-launch.log" 2>&1 </dev/null \
    6>&- 7>&- 8>&- 9>&- &
}

hourly_audit() {
  local now done_count failed_count claims prebuild_state durable qwen gpu
  local -a util_rows req health wstate wcase wpid
  now="$(date -Is)"
  mapfile -t util_rows < <(nvidia-smi --query-gpu=utilization.gpu \
    --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  done_count="$(count_files "$RUN_ROOT/state/done")"
  failed_count="$(count_files "$RUN_ROOT/state/failed")"
  claims="$(count_files "$RUN_ROOT/state/claims")"
  for gpu in 0 1; do
    req[$gpu]="$(vllm_requests "$gpu")"
    if vllm_health "$gpu"; then health[$gpu]=ok; else health[$gpu]=failed; fi
    wstate[$gpu]="$(field "$(worker_status "$gpu")" state)"
    wcase[$gpu]="$(current_case "$gpu")"
    wpid[$gpu]="$(worker_pid "$gpu")"
  done
  prebuild_state="$(field "$PREBUILD_STATUS" state)"
  durable="$(field "$PREBUILD_STATUS" durable_prebuilt)"
  qwen="$(field "$QWEN_STATUS" state)"
  if [[ ! -s "$AUDITS" ]]; then
    printf 'timestamp\tdone\tfailed\tclaims\tgpu0_util\tgpu0_health\tgpu0_requests\tgpu0_worker\tgpu0_case\tgpu1_util\tgpu1_health\tgpu1_requests\tgpu1_worker\tgpu1_case\tprebuild_state\tdurable\tqwen_state\n' > "$AUDITS"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$now" "$done_count" "$failed_count" "$claims" \
    "${util_rows[0]:-unknown}" "${health[0]}" "${req[0]}" \
    "${wstate[0]}:${wpid[0]}" "${wcase[0]}" \
    "${util_rows[1]:-unknown}" "${health[1]}" "${req[1]}" \
    "${wstate[1]}:${wpid[1]}" "${wcase[1]}" \
    "$prebuild_state" "$durable" "$qwen" >> "$AUDITS"
  event INFO all hourly_audit "" \
    "done=$done_count failed=$failed_count gpu0=${health[0]}/${util_rows[0]:-unknown}% gpu1=${health[1]}/${util_rows[1]:-unknown}% durable=${durable:-0}/300"

  # Hourly self-healing for missing supervisors and workers. Model replicas
  # are restarted only after repeated health failure to avoid a transient
  # health probe causing a costly model reload.
  for gpu in 0 1; do
    if [[ "${health[$gpu]}" == failed ]]; then
      sleep 5
      vllm_health "$gpu" || restart_model "$gpu" || true
    fi
  done
  ensure_dind_runtime_dependencies || true
  for gpu in 0 1; do
    if ! proxy_health "$gpu"; then
      repair_runtime_plumbing || true
      break
    fi
  done
  start_missing_workers || true
  start_prebuild_if_missing || true
  start_qwen_download_if_missing || true
  start_model_sequence_if_missing || true
  start_failed_rerun_sequence_if_missing || true
  start_official_eval_if_missing || true
  start_pipeline_monitor_if_missing || true
}

diagnose_zero_gpu() {
  local gpu="$1" req_now="$2" case_id state pid stale_detail terminal_detail terminal_max
  case_id="$(current_case "$gpu")"
  state="$(field "$(worker_status "$gpu")" state)"
  pid="$(worker_pid "$gpu")"
  if ! vllm_health "$gpu"; then
    event ERROR "$gpu" zero_gpu_model_unhealthy "$case_id" \
      "zero_seconds=$ZERO_THRESHOLD_SECONDS; pid=$pid"
    restart_model "$gpu" || true
    start_missing_workers || true
    return 0
  fi
  if ! worker_is_alive "$gpu"; then
    event ERROR "$gpu" zero_gpu_worker_dead "$case_id" \
      "zero_seconds=$ZERO_THRESHOLD_SECONDS; pid=$pid"
    start_missing_workers || true
    return 0
  fi
  if ! proxy_health "$gpu"; then
    event ERROR "$gpu" zero_gpu_proxy_unhealthy "$case_id" \
      "zero_seconds=$ZERO_THRESHOLD_SECONDS"
    repair_runtime_plumbing || true
    return 0
  fi
  if [[ "$state" != running ]]; then
    event INFO "$gpu" zero_gpu_expected "$case_id" \
      "worker_state=${state:-unknown}; requests=$req_now"
    return 0
  fi
  if tail_has_agent_connection_failure "$gpu"; then
    restart_stuck_attempt "$gpu" 'agent_server_connection_refused_for_3m' || true
    return 0
  fi
  terminal_detail="$(inflight_terminal_action "$gpu" 2>/dev/null || true)"
  if [[ -n "$terminal_detail" ]]; then
    if [[ "$terminal_detail" == *'terminal_action_overdue=1;'* ]]; then
      event WARN "$gpu" stalled_terminal_action "$case_id" \
        "$terminal_detail; requests=$req_now"
      terminal_max="$(grep -oE 'max_seconds=[0-9]+' <<< "$terminal_detail" | \
        head -1 | cut -d= -f2)"
      restart_stuck_attempt "$gpu" \
        "agent_terminal_action_exceeded_${terminal_max:-$TERMINAL_ACTION_MAX_SECONDS}s" 0 || true
    else
      event INFO "$gpu" zero_gpu_expected "$case_id" \
        "reason=agent_terminal_action_in_progress; $terminal_detail; requests=$req_now"
    fi
    return 0
  fi
  stale_detail="$(stale_agent_conversation "$gpu" 2>/dev/null || true)"
  if [[ -n "$stale_detail" ]]; then
    event WARN "$gpu" stale_agent_conversation "$case_id" "$stale_detail"
    if [[ "$stale_detail" == *'status=idle;'* ]]; then
      # The server completed its agent loop but the remote client never
      # returned. This usually follows repeated malformed/unknown model tool
      # calls, so it is a case-level agent failure rather than an infra retry.
      restart_stuck_attempt "$gpu" \
        "agent_conversation_idle_for_${ZERO_THRESHOLD_SECONDS}s" 0 || true
    else
      restart_stuck_attempt "$gpu" \
        "agent_conversation_running_stale_for_${ZERO_THRESHOLD_SECONDS}s" 1 || true
    fi
    return 0
  fi
  event INFO "$gpu" zero_gpu_non_model_phase "$case_id" \
    "vllm_healthy=1; worker_alive=1; no_strong_failure_signature=1; requests=$req_now"
}

write_latest() {
  local last_audit="$1" gpu0_zero="$2" gpu1_zero="$3" tmp gpu slot
  tmp="$LATEST.tmp.$$"
  {
    printf 'updated_at=%s\n' "$(date -Is)"
    printf 'pid=%s\nmode=daemon\n' "$$"
    printf 'expected_instances=%s\nmaster_select=%s\n' \
      "$EXPECTED_INSTANCES" "$MASTER_SELECT"
    printf 'sample_interval_seconds=%s\nzero_threshold_seconds=%s\n' \
      "$INTERVAL_SECONDS" "$ZERO_THRESHOLD_SECONDS"
    printf 'dind_unavailable_threshold_seconds=%s\ndind_state=%s\n' \
      "$DIND_UNAVAILABLE_THRESHOLD_SECONDS" "$DIND_STATE"
    printf 'terminal_action_max_seconds=%s\n' "$TERMINAL_ACTION_MAX_SECONDS"
    printf 'install_action_max_seconds=%s\n' "$INSTALL_ACTION_MAX_SECONDS"
    printf 'search_action_max_seconds=%s\n' "$SEARCH_ACTION_MAX_SECONDS"
    printf 'full_suite_action_max_seconds=%s\n' "$FULL_SUITE_ACTION_MAX_SECONDS"
    printf 'hourly_audit_interval_seconds=%s\nlast_hourly_audit_epoch=%s\n' \
      "$AUDIT_INTERVAL_SECONDS" "$last_audit"
    printf 'gpu0_zero_seconds=%s\ngpu1_zero_seconds=%s\n' \
      "$gpu0_zero" "$gpu1_zero"
    printf 'extra_lanes_enabled=%s\n' "$EXTRA_LANES_ENABLED"
    for gpu in 0 1; do
      slot="$(extra_worker_slot "$gpu")"
      printf '%s_pid=%s\n%s_state=%s\n%s_case=%s\n' \
        "$slot" "$(extra_worker_pid "$gpu")" \
        "$slot" "$(field "$(extra_worker_status "$gpu")" state)" \
        "$slot" "$(extra_current_case "$gpu")"
    done
    printf 'events=%s\nhourly_audits=%s\n' "$EVENTS" "$AUDITS"
  } > "$tmp"
  mv -f "$tmp" "$LATEST"
}

repair_now() {
  local gpu req terminal_guard terminal_max slot
  exec 8>"$ACTION_LOCK"
  flock -x 8
  for gpu in 0 1; do
    req="$(vllm_requests "$gpu")"
    diagnose_zero_gpu "$gpu" "$req"
  done
  if [[ "$EXTRA_LANES_ENABLED" == 1 ]]; then
    for gpu in 0 1; do
      extra_worker_is_alive "$gpu" || continue
      [[ "$(field "$(extra_worker_status "$gpu")" state)" == running ]] || continue
      terminal_guard="$(inflight_extra_terminal_action "$gpu" 2>/dev/null || true)"
      [[ "$terminal_guard" == *'terminal_action_overdue=1;'* ]] || continue
      slot="$(extra_worker_slot "$gpu")"
      terminal_max="$(grep -oE 'max_seconds=[0-9]+' <<< "$terminal_guard" | \
        head -1 | cut -d= -f2)"
      event WARN "$slot" stalled_terminal_action \
        "$(extra_current_case "$gpu")" "$terminal_guard"
      restart_extra_stuck_attempt "$gpu" \
        "agent_terminal_action_exceeded_${terminal_max:-$TERMINAL_ACTION_MAX_SECONDS}s" || true
    done
  fi
  start_missing_workers || true
  start_prebuild_if_missing || true
  start_qwen_download_if_missing || true
  start_model_sequence_if_missing || true
  start_failed_rerun_sequence_if_missing || true
  start_official_eval_if_missing || true
  start_pipeline_monitor_if_missing || true
  flock -u 8
}

daemon_loop() {
  local gpu util req now last_audit=0 dind_now previous_dind_id terminal_guard
  local dind_generation previous_dind_generation dind_unavailable_seconds=0
  local dind_unavailable_handled=0 dind_changed=0
  local slot terminal_max
  local -a rows zero_seconds prev_requests last_repair last_terminal_repair
  local -a last_extra_terminal_repair
  zero_seconds=(0 0)
  prev_requests=(0 0)
  last_repair=(0 0)
  last_terminal_repair=(0 0)
  last_extra_terminal_repair=(0 0)

  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "another experiment watchdog owns $LOCK_FILE" >&2
    exit 1
  fi
  printf '%s\n' "$$" > "$PID_FILE"
  trap 'rm -f "$PID_FILE"; exit 0' TERM INT EXIT
  event INFO all watchdog_started "" \
    "interval=$INTERVAL_SECONDS zero_threshold=$ZERO_THRESHOLD_SECONDS audit_interval=$AUDIT_INTERVAL_SECONDS"

  hourly_audit
  last_audit="$(date +%s)"
  previous_dind_id="$(field "$DIND_STATE" daemon_id)"
  previous_dind_generation="$(field "$DIND_STATE" socket_generation)"
  dind_now="$(dind_daemon_id 2>/dev/null || true)"
  dind_generation="$(dind_socket_generation 2>/dev/null || true)"
  if [[ -z "$previous_dind_id" && -n "$dind_now" ]]; then
    previous_dind_id="$dind_now"
    previous_dind_generation="$dind_generation"
    persist_dind_state "$dind_now" "$dind_generation"
  fi
  for gpu in 0 1; do prev_requests[$gpu]="$(vllm_requests "$gpu")"; done
  while true; do
    mapfile -t rows < <(nvidia-smi --query-gpu=utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    now="$(date +%s)"
    dind_now="$(dind_daemon_id 2>/dev/null || true)"
    dind_generation="$(dind_socket_generation 2>/dev/null || true)"
    if [[ -z "$dind_now" ]]; then
      dind_unavailable_seconds="$((dind_unavailable_seconds + INTERVAL_SECONDS))"
      if (( dind_unavailable_seconds >= DIND_UNAVAILABLE_THRESHOLD_SECONDS && \
            dind_unavailable_handled == 0 )); then
        exec 8>"$ACTION_LOCK"
        flock -x 8
        event ERROR all dind_daemon_unavailable "" \
          "unavailable_seconds=$dind_unavailable_seconds; active_attempts_will_retry"
        recover_active_attempts_after_dind_fault 'dind_daemon_unavailable'
        flock -u 8
        dind_unavailable_handled=1
      fi
    else
      dind_changed=0
      if [[ -n "$previous_dind_id" && "$dind_now" != "$previous_dind_id" ]]; then
        dind_changed=1
      elif [[ -n "$previous_dind_generation" && -n "$dind_generation" && \
              "$dind_generation" != "$previous_dind_generation" ]]; then
        dind_changed=1
      fi
      if (( dind_changed == 1 )); then
        exec 8>"$ACTION_LOCK"
        flock -x 8
        event ERROR all dind_daemon_restarted "" \
          "previous=$previous_dind_id current=$dind_now previous_socket=$previous_dind_generation current_socket=$dind_generation; active_attempts_will_retry"
        recover_active_attempts_after_dind_fault 'dind_daemon_generation_changed'
        ensure_dind_runtime_dependencies || true
        flock -u 8
      elif (( dind_unavailable_handled == 1 )); then
        exec 8>"$ACTION_LOCK"
        flock -x 8
        event INFO all dind_daemon_available "" \
          "daemon=$dind_now socket=$dind_generation; restoring_runtime_dependencies"
        ensure_dind_runtime_dependencies || true
        flock -u 8
      fi
      previous_dind_id="$dind_now"
      previous_dind_generation="$dind_generation"
      if (( dind_changed == 1 || dind_unavailable_handled == 1 )) || \
         [[ ! -s "$DIND_STATE" ]]; then
        persist_dind_state "$dind_now" "$dind_generation"
      fi
      dind_unavailable_seconds=0
      dind_unavailable_handled=0
    fi
    for gpu in 0 1; do
      util="$(integer_or_zero "${rows[$gpu]:-0}")"
      req="$(integer_or_zero "$(vllm_requests "$gpu")")"

      # A sleeping/blocked terminal action can coexist with occasional vLLM
      # housekeeping utilization.  Those harmless GPU blips used to reset the
      # three-minute zero counter indefinitely, so enforce the already-frozen
      # terminal deadline independently of instantaneous GPU utilization.
      terminal_guard=""
      if [[ "$(field "$(worker_status "$gpu")" state)" == running ]]; then
        terminal_guard="$(inflight_terminal_action "$gpu" 2>/dev/null || true)"
      fi
      if [[ "$terminal_guard" == *'terminal_action_overdue=1;'* ]] && \
         (( now - last_terminal_repair[gpu] >= REPAIR_COOLDOWN_SECONDS )); then
        exec 8>"$ACTION_LOCK"
        flock -x 8
        diagnose_zero_gpu "$gpu" "$req"
        flock -u 8
        last_terminal_repair[$gpu]="$now"
        zero_seconds[$gpu]=0
        prev_requests[$gpu]="$req"
        continue
      fi

      if (( util > 0 || req > prev_requests[gpu] )); then
        zero_seconds[$gpu]=0
      elif [[ "$(field "$(worker_status "$gpu")" state)" == running ]]; then
        zero_seconds[$gpu]="$((zero_seconds[gpu] + INTERVAL_SECONDS))"
      else
        zero_seconds[$gpu]=0
      fi
      prev_requests[$gpu]="$req"
      if (( zero_seconds[gpu] >= ZERO_THRESHOLD_SECONDS && now - last_repair[gpu] >= REPAIR_COOLDOWN_SECONDS )); then
        exec 8>"$ACTION_LOCK"
        flock -x 8
        diagnose_zero_gpu "$gpu" "$req"
        flock -u 8
        last_repair[$gpu]="$now"
        zero_seconds[$gpu]=0
      fi
    done

    if [[ "$EXTRA_LANES_ENABLED" == 1 ]]; then
      for gpu in 0 1; do
        extra_worker_is_alive "$gpu" || continue
        [[ "$(field "$(extra_worker_status "$gpu")" state)" == running ]] || continue
        terminal_guard="$(inflight_extra_terminal_action "$gpu" 2>/dev/null || true)"
        if [[ "$terminal_guard" == *'terminal_action_overdue=1;'* ]] && \
           (( now - last_extra_terminal_repair[gpu] >= REPAIR_COOLDOWN_SECONDS )); then
          slot="$(extra_worker_slot "$gpu")"
          terminal_max="$(grep -oE 'max_seconds=[0-9]+' <<< "$terminal_guard" | \
            head -1 | cut -d= -f2)"
          exec 8>"$ACTION_LOCK"
          flock -x 8
          event WARN "$slot" stalled_terminal_action \
            "$(extra_current_case "$gpu")" "$terminal_guard"
          restart_extra_stuck_attempt "$gpu" \
            "agent_terminal_action_exceeded_${terminal_max:-$TERMINAL_ACTION_MAX_SECONDS}s" || true
          flock -u 8
          last_extra_terminal_repair[$gpu]="$now"
        fi
      done
    fi
    if (( now - last_audit >= AUDIT_INTERVAL_SECONDS )); then
      exec 8>"$ACTION_LOCK"
      flock -x 8
      hourly_audit
      flock -u 8
      last_audit="$now"
    fi
    # A peer waiting at the two-GPU image-ready barrier should not have to
    # wait until the next hourly audit if the other worker exited.
    start_missing_workers || true
    write_latest "$last_audit" "${zero_seconds[0]}" "${zero_seconds[1]}"
    sleep "$INTERVAL_SECONDS"
  done
}

case "$MODE" in
  --daemon)
    daemon_loop
    ;;
  --hourly-audit)
    exec 8>"$ACTION_LOCK"
    flock -x 8
    hourly_audit
    ;;
  --repair-now)
    repair_now
    ;;
  *)
    echo "usage: $0 [--daemon|--hourly-audit|--repair-now]" >&2
    exit 2
    ;;
esac
