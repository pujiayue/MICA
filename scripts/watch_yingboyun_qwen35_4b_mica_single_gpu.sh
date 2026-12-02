#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/root/MICA/code_ready}"
ROOT="${WATCH_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/watchdog}"
INTERVAL="${WATCH_INTERVAL:-60}"
ENDPOINT_FAIL_LIMIT="${ENDPOINT_FAIL_LIMIT:-3}"
RESULTS_UPDATE_EVERY="${RESULTS_UPDATE_EVERY:-15}"
STALE_AGENT_TOOL_SECONDS="${STALE_AGENT_TOOL_SECONDS:-900}"
BROAD_AGENT_TEST_SECONDS="${BROAD_AGENT_TEST_SECONDS:-180}"
EXTERNAL_NETWORK_WAIT_SECONDS="${EXTERNAL_NETWORK_WAIT_SECONDS:-180}"
STALE_CASE_LOG_SECONDS="${STALE_CASE_LOG_SECONDS:-600}"

TOP_ROOT=/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu
TOP_SCRIPT="$CODE/scripts/supervise_yingboyun_qwen35_4b_skills_then_layers.sh"
SKILLS_ROOT="$TOP_ROOT/skills_training"
FORMAL_ROOT="$TOP_ROOT/formal_layers"
CPU_ROOT=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b/official_eval
CPU_SCRIPT="$CODE/scripts/supervise_yingboyun_qwen35_4b_comparison_official_eval.sh"
CPU_SUMMARY="$CPU_ROOT/evaluation/summary.json"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"

# This controller belongs to the retired MICA L1-L3 algorithm. Keep a hard
# executable guard so a pod/GPU remount cannot revive it from stale state.
OLD_LAYERS_MARKER="$TOP_ROOT/formal_layers/OLD_L1-L3.json"
if [[ -e "$OLD_LAYERS_MARKER" ]]; then
  mkdir -p "$ROOT"
  printf '[%s] disabled: old_L1-L3 marker=%s\n' \
    "$(date -Is)" "$OLD_LAYERS_MARKER" >>"$ROOT/watchdog.log"
  exit 0
fi

LOG="$ROOT/watchdog.log"
STATUS="$ROOT/watchdog.status"
PID_FILE="$ROOT/watchdog.pid"
LOCK_FILE="$ROOT/watchdog.lock"
DIND_ID_FILE="$ROOT/dind.id"

mkdir -p "$ROOT"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"
cleanup_pid_file() {
  local owner
  owner="$(cat "$PID_FILE" 2>/dev/null || true)"
  [[ "$owner" == "$$" ]] && rm -f "$PID_FILE"
}
trap cleanup_pid_file EXIT
trap 'exit 0' TERM INT

log() { printf '[%s] %s\n' "$(date -Is)" "$*" >>"$LOG"; }

field() {
  local file="$1" key="$2"
  sed -n "s/^${key}=//p" "$file" 2>/dev/null | head -1
}

pid_matches() {
  local file="$1" needle="$2" pid cmd
  pid="$(cat "$file" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *"$needle"* ]]
}

launch_top() {
  local gpu_count
  gpu_count="$(nvidia-smi -L 2>/dev/null | wc -l)"
  log "ACTION start Qwen3.5-4B two-GPU-capable top controller gpu_count=$gpu_count"
  nohup setsid env RETRY_STALE_BLOCKED=1 DUAL_GPU_SKILLS=1 \
    "$TOP_SCRIPT" >>"$TOP_ROOT/watchdog-launch.log" 2>&1 </dev/null &
}

launch_cpu_eval() {
  log "ACTION start CPU comparison official evaluator"
  nohup setsid "$CPU_SCRIPT" >>"$CPU_ROOT/watchdog-launch.log" 2>&1 </dev/null &
}

endpoint_ok() {
  local port="$1"
  curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${port}/health" \
    >/dev/null 2>&1
}

cpu_progress() {
  python3 -S - "$CPU_SUMMARY" <<'PY' 2>/dev/null || printf 'unavailable'
import json,sys
try:
    data=json.load(open(sys.argv[1]))
    rows=list((data.get("models") or {}).values())
    terminal=sum(int(x.get("terminal",0)) for x in rows)
    total=sum(int(x.get("terminal",0))+int(x.get("pending",0)) for x in rows)
    resolved=sum(int(x.get("resolved",0)) for x in rows)
    errors=sum(int(x.get("eval_error",0)) for x in rows)
    print(f"{terminal}/{total}:resolved={resolved}:eval_error={errors}")
except Exception:
    print("unavailable")
PY
}

find_stale_agent_tool() {
  local supervisor_pid="$1"
  python3 -S - "$supervisor_pid" "$STALE_AGENT_TOOL_SECONDS" "$BROAD_AGENT_TEST_SECONDS" "$EXTERNAL_NETWORK_WAIT_SECONDS" <<'PY'
import os
import re
import shlex
import subprocess
import sys

root = int(sys.argv[1])
minimum_age = int(sys.argv[2])
broad_test_age = int(sys.argv[3])
external_network_age = int(sys.argv[4])
output = subprocess.check_output(
    ["ps", "-eo", "pid=,ppid=,pgid=,etimes=,args="],
    text=True,
)
rows = {}
children = {}
for line in output.splitlines():
    parts = line.strip().split(None, 4)
    if len(parts) != 5:
        continue
    try:
        pid, ppid, pgid, elapsed = map(int, parts[:4])
    except ValueError:
        continue
    command = parts[4]
    rows[pid] = (ppid, pgid, elapsed, command)
    children.setdefault(ppid, []).append(pid)

descendants = set()
stack = list(children.get(root, ()))
while stack:
    pid = stack.pop()
    if pid in descendants:
        continue
    descendants.add(pid)
    stack.extend(children.get(pid, ()))

excluded = (
    "docker ", "dockerd", "containerd", "buildctl", "buildx",
    "persist_swebench", "run_ca_rewind_loop", "vllm", "hookllm",
    "supervisor", "watch_yingboyun", "ssh ",
)
candidates = []

try:
    socket_output = subprocess.check_output(
        ["ss", "-H", "-tpn", "state", "syn-sent"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
except (OSError, subprocess.SubprocessError):
    socket_output = ""
external_wait_pids = {
    int(match.group(1))
    for match in re.finditer(r"pid=(\d+)", socket_output)
}

def is_untargeted_test_suite(command):
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    if not parts:
        return False
    if os.path.basename(parts[0]).startswith("python"):
        parts = parts[1:]
    if len(parts) >= 2 and parts[:2] == ["-m", "pytest"]:
        parts = parts[2:]
    elif parts and os.path.basename(parts[0]) in {"pytest", "py.test", "runtests.py"}:
        parts = parts[1:]
    else:
        return False
    return all(part.startswith("-") for part in parts)

for pid in descendants:
    ppid, pgid, elapsed, command = rows.get(pid, (0, 0, 0, ""))
    parent_command = rows.get(ppid, (0, 0, 0, ""))[3]
    lower = command.lower()
    broad_test = is_untargeted_test_suite(command)
    if broad_test:
        effective_age = broad_test_age
        kind = "broad_test"
    elif pid in external_wait_pids:
        effective_age = external_network_age
        kind = "external_network_wait"
    else:
        effective_age = minimum_age
        kind = "generic"
    if elapsed < effective_age or pgid != pid:
        continue
    if "bash -i" not in parent_command:
        continue
    if any(token in lower for token in excluded):
        continue
    candidates.append((elapsed, pid, pgid, effective_age, kind, command))

if candidates:
    elapsed, pid, pgid, effective_age, kind, command = max(candidates)
    command = command.replace("\t", " ").replace("\n", " ")
    print(f"{pid}\t{pgid}\t{elapsed}\t{effective_age}\t{kind}\t{command}")
PY
}

interrupt_stale_agent_tool() {
  local supervisor_pid="$1"
  local candidate pid pgid elapsed effective_age kind command current_pgid current_elapsed current_command
  candidate="$(find_stale_agent_tool "$supervisor_pid")"
  [[ -n "$candidate" ]] || return 1
  IFS=$'\t' read -r pid pgid elapsed effective_age kind command <<< "$candidate"

  [[ "$pid" =~ ^[0-9]+$ && "$pgid" =~ ^[0-9]+$ && "$elapsed" =~ ^[0-9]+$ && "$effective_age" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  read -r current_pgid current_elapsed current_command < <(
    ps -o pgid=,etimes=,args= -p "$pid" 2>/dev/null | sed -e 's/^[[:space:]]*//'
  )
  [[ "$current_pgid" == "$pgid" && "$current_pgid" == "$pid" ]] || return 1
  (( current_elapsed >= effective_age )) || return 1

  log "ACTION stale agent tool detected: kind=$kind supervisor_pid=$supervisor_pid pid=$pid pgid=$pgid elapsed=${elapsed}s limit=${effective_age}s cmd=$command; sending TERM to isolated process group"
  kill -TERM -- "-$pgid" 2>/dev/null || return 1
  for _ in {1..10}; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  current_pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
  if [[ "$current_pgid" == "$pgid" ]]; then
    log "ACTION stale agent tool ignored TERM: pid=$pid pgid=$pgid; sending KILL"
    kill -KILL -- "-$pgid" 2>/dev/null || true
  fi
}

find_stale_case_worker() {
  local supervisor_pid="$1"
  python3 -S - "$supervisor_pid" "$STALE_CASE_LOG_SECONDS" <<'PY'
import subprocess
import sys

root = int(sys.argv[1])
minimum_age = int(sys.argv[2])
output = subprocess.check_output(
    ["ps", "-eo", "pid=,ppid=,pgid=,etimes=,args="],
    text=True,
)
rows = {}
children = {}
for line in output.splitlines():
    parts = line.strip().split(None, 4)
    if len(parts) != 5:
        continue
    try:
        pid, ppid, pgid, elapsed = map(int, parts[:4])
    except ValueError:
        continue
    rows[pid] = (ppid, pgid, elapsed, parts[4])
    children.setdefault(ppid, []).append(pid)

for pid in children.get(root, ()):
    ppid, pgid, elapsed, command = rows[pid]
    if elapsed < minimum_age or not command.startswith(("mica_worker_", "mica_orchestrator")):
        continue
    descendants = set()
    stack = list(children.get(pid, ()))
    while stack:
        child = stack.pop()
        if child in descendants:
            continue
        descendants.add(child)
        stack.extend(children.get(child, ()))
    # Agent tools normally create their own process group below an interactive
    # shell.  MICA's post-agent validation is different: `docker build` is
    # spawned directly by the worker and inherits the supervisor's process
    # group.  Treat both forms as active work so a quiet, long-running
    # BuildKit/SWE-bench validation is not mistaken for a wedged worker.
    def is_validation_process(command):
        lower = command.lower()
        return (
            lower.startswith("docker build ")
            or "docker-buildx buildx build" in lower
            or "buildctl build" in lower
            or "/tmp/run.sh" in lower
            or "/tmp/eval.sh" in lower
        )

    active_tool = any(
        (
            rows[child][1] == child
            and "bash -i" in rows.get(rows[child][0], (0, 0, 0, ""))[3]
        )
        or is_validation_process(rows[child][3])
        for child in descendants
    )
    if active_tool:
        continue
    command = command.replace("\t", " ").replace("\n", " ")
    print(f"{pid}\t{elapsed}\t{command}")
    break
PY
}

interrupt_stale_case_worker() {
  local supervisor_pid="$1" supervisor_log="$2"
  local first_mtime now log_age candidate pid elapsed command current_ppid current_command second_mtime
  first_mtime="$(stat -c %Y "$supervisor_log" 2>/dev/null || printf '0')"
  now="$(date +%s)"
  [[ "$first_mtime" =~ ^[0-9]+$ ]] || return 1
  log_age=$((now - first_mtime))
  (( log_age >= STALE_CASE_LOG_SECONDS )) || return 1

  candidate="$(find_stale_case_worker "$supervisor_pid")"
  [[ -n "$candidate" ]] || return 1
  IFS=$'\t' read -r pid elapsed command <<< "$candidate"
  [[ "$pid" =~ ^[0-9]+$ && "$elapsed" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  current_ppid="$(ps -p "$pid" -o ppid= 2>/dev/null | tr -d ' ' || true)"
  current_command="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$current_ppid" == "$supervisor_pid" ]] || return 1
  [[ "$current_command" == mica_worker_* || "$current_command" == mica_orchestrator* ]] || return 1

  second_mtime="$(stat -c %Y "$supervisor_log" 2>/dev/null || printf '0')"
  now="$(date +%s)"
  [[ "$second_mtime" == "$first_mtime" ]] || return 1
  (( now - second_mtime >= STALE_CASE_LOG_SECONDS )) || return 1

  log "ACTION stale case worker detected: supervisor_pid=$supervisor_pid pid=$pid elapsed=${elapsed}s log_age=${log_age}s cmd=$command; sending TERM to worker only"
  kill -TERM "$pid" 2>/dev/null || return 1
  for _ in {1..10}; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  current_ppid="$(ps -p "$pid" -o ppid= 2>/dev/null | tr -d ' ' || true)"
  if [[ "$current_ppid" == "$supervisor_pid" ]]; then
    log "ACTION stale case worker ignored TERM: pid=$pid; sending KILL"
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

endpoint_bad=0
lane0_endpoint_bad=0
lane1_endpoint_bad=0
all_idle_checks=0
gpu0_idle_checks=0
gpu1_idle_checks=0
tick=0
last_action=none
log "START interval=${INTERVAL}s endpoint_fail_limit=$ENDPOINT_FAIL_LIMIT"

while true; do
  tick=$((tick + 1))
  last_action=none

  if ! service cron status >/dev/null 2>&1; then
    service cron start >/dev/null 2>&1 || true
    log "ACTION restart cron scheduler"
    last_action=start_cron
  fi

  top_alive=0
  if pid_matches "$TOP_ROOT/supervisor.pid" supervise_yingboyun_qwen35_4b_skills_then_layers.sh; then
    top_alive=1
  else
    top_state="$(field "$TOP_ROOT/supervisor.status" state)"
    if [[ "$top_state" != complete && "$top_state" != blocked ]]; then
      launch_top
      last_action=start_top
      sleep 2
      pid_matches "$TOP_ROOT/supervisor.pid" supervise_yingboyun_qwen35_4b_skills_then_layers.sh && top_alive=1
    fi
  fi

  cpu_alive=0
  if pid_matches "$CPU_ROOT/supervisor.pid" supervise_yingboyun_qwen35_4b_comparison_official_eval.sh; then
    cpu_alive=1
  elif [[ ! -e "$CPU_ROOT/evaluation/OFFICIAL_TERMINAL" ]]; then
    launch_cpu_eval
    last_action=start_cpu_eval
    sleep 2
    pid_matches "$CPU_ROOT/supervisor.pid" supervise_yingboyun_qwen35_4b_comparison_official_eval.sh && cpu_alive=1
  fi

  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  dind_state=unavailable
  dind_id=""
  if [[ -n "$docker_socket" ]]; then
    dind_id="$(DOCKER_API_VERSION=1.45 timeout 8 docker -H "unix://$docker_socket" info --format '{{.ID}}' 2>/dev/null || true)"
    [[ -n "$dind_id" ]] && dind_state=ready
  fi
  old_dind_id="$(cat "$DIND_ID_FILE" 2>/dev/null || true)"
  if [[ -n "$dind_id" && "$dind_id" != "$old_dind_id" ]]; then
    [[ -n "$old_dind_id" ]] && log "EVENT DinD replaced old=$old_dind_id new=$dind_id"
    printf '%s\n' "$dind_id" >"$DIND_ID_FILE"
  fi

  gpu_lines="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits 2>/dev/null || true)"
  gpu_count="$(printf '%s\n' "$gpu_lines" | sed '/^[[:space:]]*$/d' | wc -l)"
  max_util="$(printf '%s\n' "$gpu_lines" | awk -F, 'BEGIN{m=0} {gsub(/ /,"",$2); if($2+0>m)m=$2+0} END{print m}')"
  gpu0_util="$(printf '%s\n' "$gpu_lines" | awk -F, '$1+0==0 {gsub(/ /,"",$2); print $2+0}')"
  gpu1_util="$(printf '%s\n' "$gpu_lines" | awk -F, '$1+0==1 {gsub(/ /,"",$2); print $2+0}')"
  if [[ -n "$gpu0_util" && "$gpu0_util" -eq 0 ]]; then
    gpu0_idle_checks=$((gpu0_idle_checks + 1))
  else
    gpu0_idle_checks=0
  fi
  if [[ -n "$gpu1_util" && "$gpu1_util" -eq 0 ]]; then
    gpu1_idle_checks=$((gpu1_idle_checks + 1))
  else
    gpu1_idle_checks=0
  fi
  if [[ "$gpu_count" -gt 0 && "$max_util" -eq 0 ]]; then
    all_idle_checks=$((all_idle_checks + 1))
  else
    all_idle_checks=0
  fi

  top_phase="$(field "$TOP_ROOT/supervisor.status" phase)"
  skills_state="$(field "$SKILLS_ROOT/supervisor.status" state)"
  skills_phase="$(field "$SKILLS_ROOT/supervisor.status" phase)"
  skills_task="$(field "$SKILLS_ROOT/supervisor.status" task)"
  skills_pending="$(field "$SKILLS_ROOT/supervisor.status" ordinary_pending)"
  skills_retryable="$(field "$SKILLS_ROOT/supervisor.status" ordinary_retryable)"
  skills_successful="$(field "$SKILLS_ROOT/supervisor.status" successful)"
  lane0_root="$SKILLS_ROOT/parallel/lane0"
  lane1_root="$SKILLS_ROOT/parallel/lane1"
  lane0_state="$(field "$lane0_root/supervisor.status" state)"
  lane0_phase="$(field "$lane0_root/supervisor.status" phase)"
  lane0_task="$(field "$lane0_root/supervisor.status" task)"
  lane1_state="$(field "$lane1_root/supervisor.status" state)"
  lane1_phase="$(field "$lane1_root/supervisor.status" phase)"
  lane1_task="$(field "$lane1_root/supervisor.status" task)"
  formal_state="$(field "$FORMAL_ROOT/supervisor.status" state)"
  formal_phase="$(field "$FORMAL_ROOT/supervisor.status" phase)"

  expect_endpoints=0
  stage_pid_file=""
  stage_needle=""
  parallel_skills=0
  if [[ "$top_phase" == qwen35_4b_train150_skills_parallel ]]; then
    parallel_skills=1
  elif [[ "$top_phase" == qwen35_4b_train150_skills* && "$skills_state" == running ]]; then
    case "$skills_phase" in
      ordinary_training|ground_truth_training)
        expect_endpoints=1
        stage_pid_file="$SKILLS_ROOT/supervisor.pid"
        stage_needle=supervise_yingboyun_lite_skills_training.sh
        ;;
    esac
  elif [[ "$top_phase" == formal_l1_l2_l3 && "$formal_state" == running \
          && "$formal_phase" != starting && "$formal_phase" != starting_* ]]; then
    # The formal supervisor loads three model endpoints sequentially.  Checking
    # all ports during starting_* phases caused a healthy but slow HookLLM load
    # to be terminated after three minutes.  Once start_stack completes, every
    # later formal phase must keep all endpoints healthy.
    expect_endpoints=1
    stage_pid_file="$FORMAL_ROOT/supervisor.pid"
    stage_needle=supervise_yingboyun_qwen35_4b_formal_layers.sh
  fi

  endpoint_state=not_expected
  if (( parallel_skills == 1 )); then
    endpoint_state=ready
    for lane in 0 1; do
      if [[ "$lane" == 0 ]]; then
        lane_root="$lane0_root"; lane_state="$lane0_state"; lane_phase="$lane0_phase"
        required_ports=(8000 8011 8012)
      else
        lane_root="$lane1_root"; lane_state="$lane1_state"; lane_phase="$lane1_phase"
        required_ports=(8200 8211 8212)
      fi
      if [[ "$lane_state" == running && "$lane_phase" == ground_truth_training ]]; then
        lane_ready=1
        for port in "${required_ports[@]}"; do
          endpoint_ok "$port" || { lane_ready=0; endpoint_state="failed:lane${lane}:$port"; break; }
        done
        if [[ "$lane" == 0 ]]; then
          (( lane_ready == 1 )) && lane0_endpoint_bad=0 || lane0_endpoint_bad=$((lane0_endpoint_bad + 1))
          lane_bad=$lane0_endpoint_bad
        else
          (( lane_ready == 1 )) && lane1_endpoint_bad=0 || lane1_endpoint_bad=$((lane1_endpoint_bad + 1))
          lane_bad=$lane1_endpoint_bad
        fi
        if (( lane_bad >= ENDPOINT_FAIL_LIMIT )) && \
           pid_matches "$lane_root/supervisor.pid" supervise_yingboyun_lite_skills_training.sh; then
          stage_pid="$(cat "$lane_root/supervisor.pid")"
          log "ACTION terminate unhealthy skills lane${lane} pid=$stage_pid after $lane_bad checks"
          kill -TERM "$stage_pid" 2>/dev/null || true
          if [[ "$lane" == 0 ]]; then
            lane0_endpoint_bad=0
          else
            lane1_endpoint_bad=0
          fi
          last_action="restart_unhealthy_lane${lane}"
        fi
      elif [[ "$lane_state" != complete ]]; then
        endpoint_state=starting
      fi
    done
  elif (( expect_endpoints == 1 )); then
    endpoint_state=ready
    required_ports=(8000 8011 8012)
    (( gpu_count >= 4 )) && required_ports+=(8003)
    for port in "${required_ports[@]}"; do
      if ! endpoint_ok "$port"; then
        endpoint_state="failed:$port"
        break
      fi
    done
    if [[ "$endpoint_state" == ready ]]; then
      endpoint_bad=0
    else
      endpoint_bad=$((endpoint_bad + 1))
      log "WARN endpoint check ${endpoint_bad}/${ENDPOINT_FAIL_LIMIT}: $endpoint_state"
      if (( endpoint_bad >= ENDPOINT_FAIL_LIMIT )) && pid_matches "$stage_pid_file" "$stage_needle"; then
        stage_pid="$(cat "$stage_pid_file")"
        log "ACTION terminate unhealthy stage pid=$stage_pid after $endpoint_bad checks"
        kill -TERM "$stage_pid" 2>/dev/null || true
        endpoint_bad=0
        last_action=restart_unhealthy_stage
      fi
    fi
  else
    endpoint_bad=0
  fi

  if (( all_idle_checks == 3 )); then
    log "EVENT all GPUs sampled idle for 3 checks; phase=$top_phase skills_phase=$skills_phase endpoints=$endpoint_state dind=$dind_state"
  fi

  repair_scan_seconds=$BROAD_AGENT_TEST_SECONDS
  (( EXTERNAL_NETWORK_WAIT_SECONDS < repair_scan_seconds )) && repair_scan_seconds=$EXTERNAL_NETWORK_WAIT_SECONDS
  stale_idle_checks=$(( (repair_scan_seconds + INTERVAL - 1) / INTERVAL ))
  repair_pid_file=""
  repair_needle=""
  repair_log=""
  if [[ "$top_phase" == qwen35_4b_train150_skills \
        && ( "$skills_phase" == ordinary_training || "$skills_phase" == ground_truth_training ) ]]; then
    repair_pid_file="$SKILLS_ROOT/supervisor.pid"
    repair_needle=supervise_yingboyun_lite_skills_training.sh
    repair_log="$SKILLS_ROOT/supervisor.log"
  elif [[ "$top_phase" == formal_l1_l2_l3 && "$formal_state" == running \
          && "$formal_phase" == formal_l[123]* ]]; then
    repair_pid_file="$FORMAL_ROOT/supervisor.pid"
    repair_needle=supervise_yingboyun_qwen35_4b_formal_layers.sh
    case "$formal_phase" in
      formal_l1*) repair_log="$FORMAL_ROOT/formal_l1/generation/run.log" ;;
      formal_l2*) repair_log="$FORMAL_ROOT/formal_l2/generation/run.log" ;;
      formal_l3*) repair_log="$FORMAL_ROOT/formal_l3/generation/run.log" ;;
    esac
  fi
  if [[ "$endpoint_state" == ready && -n "$repair_pid_file" ]] \
     && (( all_idle_checks >= stale_idle_checks )) \
     && pid_matches "$repair_pid_file" "$repair_needle"; then
    repair_pid="$(cat "$repair_pid_file")"
    if interrupt_stale_agent_tool "$repair_pid"; then
      last_action=interrupted_stale_agent_tool
      all_idle_checks=0
    fi
  fi

  stale_case_idle_checks=$(( (STALE_CASE_LOG_SECONDS + INTERVAL - 1) / INTERVAL ))
  if [[ "$endpoint_state" == ready && -n "$repair_pid_file" && -n "$repair_log" ]] \
     && (( all_idle_checks >= stale_case_idle_checks )) \
     && pid_matches "$repair_pid_file" "$repair_needle"; then
    repair_pid="$(cat "$repair_pid_file")"
    if interrupt_stale_case_worker "$repair_pid" "$repair_log"; then
      last_action=interrupted_stale_case_worker
      all_idle_checks=0
    fi
  fi

  if (( parallel_skills == 1 )); then
    if (( gpu0_idle_checks == 3 )); then
      log "EVENT GPU0 sampled idle for 3 checks; lane_phase=$lane0_phase endpoints=$endpoint_state dind=$dind_state"
    fi
    if (( gpu1_idle_checks == 3 )); then
      log "EVENT GPU1 sampled idle for 3 checks; lane_phase=$lane1_phase endpoints=$endpoint_state dind=$dind_state"
    fi
    if [[ "$lane0_phase" == ground_truth_training ]] && \
       (( gpu0_idle_checks >= stale_idle_checks )) && \
       pid_matches "$lane0_root/supervisor.pid" supervise_yingboyun_lite_skills_training.sh; then
      lane_pid="$(cat "$lane0_root/supervisor.pid")"
      if interrupt_stale_agent_tool "$lane_pid"; then
        last_action=repair_stale_lane0_tool
        gpu0_idle_checks=0
      fi
    fi
    if [[ "$lane1_phase" == ground_truth_training ]] && \
       (( gpu1_idle_checks >= stale_idle_checks )) && \
       pid_matches "$lane1_root/supervisor.pid" supervise_yingboyun_lite_skills_training.sh; then
      lane_pid="$(cat "$lane1_root/supervisor.pid")"
      if interrupt_stale_agent_tool "$lane_pid"; then
        last_action=repair_stale_lane1_tool
        gpu1_idle_checks=0
      fi
    fi
  fi

  if (( tick % RESULTS_UPDATE_EVERY == 0 )); then
    python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
  fi

  top_ok="$top_alive"
  [[ "$(field "$TOP_ROOT/supervisor.status" state)" == complete ]] && top_ok=1
  cpu_ok="$cpu_alive"
  [[ -e "$CPU_ROOT/evaluation/OFFICIAL_TERMINAL" ]] && cpu_ok=1
  monitor_state=running
  [[ "$top_ok" == 1 && "$cpu_ok" == 1 && "$endpoint_state" != failed:* && "$dind_state" == ready ]] || monitor_state=degraded
  tmp="$STATUS.tmp.$$"
  {
    printf 'updated_at=%s\n' "$(date -Is)"
    printf 'state=%s\n' "$monitor_state"
    printf 'pid=%s\n' "$$"
    printf 'interval_seconds=%s\n' "$INTERVAL"
    printf 'top_alive=%s\ntop_phase=%s\n' "$top_alive" "$top_phase"
    printf 'cpu_eval_alive=%s\ncpu_progress=%s\n' "$cpu_alive" "$(cpu_progress)"
    printf 'skills_state=%s\nskills_phase=%s\nskills_task=%s\n' "$skills_state" "$skills_phase" "$skills_task"
    printf 'skills_pending=%s\nskills_retryable=%s\nskills_successful=%s\n' "$skills_pending" "$skills_retryable" "$skills_successful"
    printf 'lane0_state=%s\nlane0_phase=%s\nlane0_task=%s\nlane0_endpoint_bad=%s\n' \
      "$lane0_state" "$lane0_phase" "$lane0_task" "$lane0_endpoint_bad"
    printf 'lane1_state=%s\nlane1_phase=%s\nlane1_task=%s\nlane1_endpoint_bad=%s\n' \
      "$lane1_state" "$lane1_phase" "$lane1_task" "$lane1_endpoint_bad"
    printf 'formal_state=%s\n' "$formal_state"
    printf 'gpu_count=%s\ngpu_max_util=%s\nall_gpu_idle_checks=%s\n' "$gpu_count" "$max_util" "$all_idle_checks"
    printf 'gpu0_util=%s\ngpu0_idle_checks=%s\ngpu1_util=%s\ngpu1_idle_checks=%s\n' \
      "$gpu0_util" "$gpu0_idle_checks" "$gpu1_util" "$gpu1_idle_checks"
    printf 'stale_agent_tool_seconds=%s\n' "$STALE_AGENT_TOOL_SECONDS"
    printf 'broad_agent_test_seconds=%s\n' "$BROAD_AGENT_TEST_SECONDS"
    printf 'external_network_wait_seconds=%s\n' "$EXTERNAL_NETWORK_WAIT_SECONDS"
    printf 'stale_case_log_seconds=%s\n' "$STALE_CASE_LOG_SECONDS"
    printf 'endpoint_state=%s\nendpoint_bad_checks=%s\n' "$endpoint_state" "$endpoint_bad"
    printf 'dind_state=%s\ndind_id=%s\n' "$dind_state" "$dind_id"
    printf 'last_action=%s\nlog=%s\n' "$last_action" "$LOG"
  } >"$tmp"
  mv -f "$tmp" "$STATUS"

  sleep "$INTERVAL"
done
