#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/MICA/code_ready}"
RUN_ROOT="${RUN_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300/baseline/gptoss20b-swe-lite-full300-base-seed20260727}"
LOG_ROOT="${LOG_ROOT:-/root/data/mica_experiments/yingboyun_lite_experiment_watchdog}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-2}"
TARGET_RUNTIME_BARRIER="${TARGET_RUNTIME_BARRIER:-4}"
TARGET_WORKER_GENERATION="${TARGET_WORKER_GENERATION:-20260828-parallel-restore-tail-v2}"
STATE_ROOT="${STATE_ROOT:-$RUN_ROOT/state}"
RUNTIME_READY_DIR="${RUNTIME_READY_DIR:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-runtime-ready/gptoss20b-swe-lite-full300-base-seed20260727}"
PRIORITY_DIR="${PRIORITY_DIR:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-priority}"

mkdir -p "$LOG_ROOT"
LOG_FILE="$LOG_ROOT/lane-upgrade.log"
STATUS_FILE="$LOG_ROOT/lane-upgrade.status"
LOCK_FILE="$LOG_ROOT/lane-upgrade.lock"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  exit 0
fi

slots=(gpu0 gpu0b gpu1 gpu1b)
declare -A target_pid=()
declare -A upgraded=()

log() {
  printf '%s %s\n' "$(date -Is)" "$*" >>"$LOG_FILE"
}

field() {
  local file="$1" key="$2"
  awk -F= -v key="$key" '$1 == key {sub(/^[^=]*=/, ""); print; exit}' "$file" 2>/dev/null || true
}

pid_alive() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

worker_matches() {
  local pid="$1"
  pid_alive "$pid" || return 1
  tr '\0' ' ' </proc/"$pid"/cmdline 2>/dev/null | grep -Fq "$REPO_DIR/scripts/run_durable_swe_lite_baseline_worker.sh"
}

cleanup_dead_target() {
  local slot="$1" pid="$2" status="$RUN_ROOT/workers/$slot/worker.status"
  local instance claim claim_pid marker marker_pid
  instance="$(field "$status" instance_id)"
  if [[ -n "$instance" ]]; then
    claim="$STATE_ROOT/claims/$instance.claim"
    claim_pid="$(field "$claim" pid)"
    if [[ -f "$claim" && "$claim_pid" == "$pid" && ! -f "$STATE_ROOT/done/$instance" && ! -f "$STATE_ROOT/failed/$instance" ]]; then
      rm -f -- "$claim"
      log "slot=$slot removed_stale_claim=$instance dead_pid=$pid"
    fi
  fi
  marker="$RUNTIME_READY_DIR/$slot.ready"
  marker_pid="$(field "$marker" pid)"
  if [[ -f "$marker" && "$marker_pid" == "$pid" ]]; then
    rm -f -- "$marker"
  fi
  marker="$PRIORITY_DIR/$slot.wait"
  marker_pid="$(field "$marker" pid)"
  if [[ -f "$marker" && "$marker_pid" == "$pid" ]]; then
    rm -f -- "$marker"
  fi
}

write_status() {
  local complete=0 slot status pid barrier generation state
  {
    printf 'updated_at=%s\n' "$(date -Is)"
    for slot in "${slots[@]}"; do
      status="$RUN_ROOT/workers/$slot/worker.status"
      pid="$(field "$status" pid)"
      barrier="$(field "$status" runtime_barrier_workers)"
      generation="$(field "$status" worker_generation)"
      state="$(field "$status" state)"
      printf '%s_target_pid=%s\n' "$slot" "${target_pid[$slot]:-none}"
      printf '%s_current_pid=%s\n' "$slot" "${pid:-none}"
      printf '%s_state=%s\n' "$slot" "${state:-unknown}"
      printf '%s_runtime_barrier=%s\n' "$slot" "${barrier:-legacy}"
      printf '%s_worker_generation=%s\n' "$slot" "${generation:-legacy}"
      printf '%s_upgraded=%s\n' "$slot" "${upgraded[$slot]:-0}"
      [[ "${upgraded[$slot]:-0}" == 1 ]] && complete=$((complete + 1))
    done
    printf 'upgraded_workers=%s\n' "$complete"
    printf 'target_workers=%s\n' "${#slots[@]}"
  } >"$STATUS_FILE"
}

for slot in "${slots[@]}"; do
  status="$RUN_ROOT/workers/$slot/worker.status"
  target_pid[$slot]="$(field "$status" pid)"
  upgraded[$slot]=0
  if [[ -z "${target_pid[$slot]}" ]]; then
    target_pid[$slot]="none"
  fi
done
log "start target_gpu0=${target_pid[gpu0]} target_gpu0b=${target_pid[gpu0b]} target_gpu1=${target_pid[gpu1]} target_gpu1b=${target_pid[gpu1b]} target_barrier=$TARGET_RUNTIME_BARRIER target_generation=$TARGET_WORKER_GENERATION"

while true; do
  all_done=1
  for slot in "${slots[@]}"; do
    [[ "${upgraded[$slot]}" == 1 ]] && continue
    all_done=0
    status="$RUN_ROOT/workers/$slot/worker.status"
    current_pid="$(field "$status" pid)"
    state="$(field "$status" state)"
    barrier="$(field "$status" runtime_barrier_workers)"
    generation="$(field "$status" worker_generation)"
    target="${target_pid[$slot]}"

    if [[ -n "$current_pid" ]] && worker_matches "$current_pid" && \
       [[ "$barrier" == "$TARGET_RUNTIME_BARRIER" && "$generation" == "$TARGET_WORKER_GENERATION" ]]; then
      upgraded[$slot]=1
      log "slot=$slot compliant pid=$current_pid previous_target=$target barrier=$barrier generation=$generation"
      continue
    fi

    if [[ -n "$current_pid" && "$current_pid" != "$target" ]] && worker_matches "$current_pid"; then
      # A watchdog that had not yet reloaded can briefly replace a lane with
      # another legacy worker. Adopt that PID and roll it at its next safe
      # non-running state instead of waiting forever on the original PID.
      target_pid[$slot]="$current_pid"
      target="$current_pid"
      log "slot=$slot adopted_noncompliant_replacement pid=$current_pid barrier=${barrier:-legacy} generation=${generation:-legacy}"
    fi

    if [[ "$target" == none ]] || ! worker_matches "$target"; then
      [[ "$target" != none ]] && cleanup_dead_target "$slot" "$target"
      continue
    fi

    # Never interrupt an active model attempt. Stop only in setup/wait states;
    # the watchdog then launches the same slot from the newly deployed script.
    if [[ -n "$state" && "$state" != running ]]; then
      sid="$(ps -o sid= -p "$target" 2>/dev/null | tr -d ' ' || true)"
      log "slot=$slot safe_stop pid=$target state=$state sid=${sid:-unknown}"
      if [[ "$sid" == "$target" ]]; then
        kill -TERM -- "-$target" 2>/dev/null || true
      else
        kill -TERM "$target" 2>/dev/null || true
      fi
      for _ in $(seq 1 10); do
        pid_alive "$target" || break
        sleep 1
      done
      if ! pid_alive "$target"; then
        cleanup_dead_target "$slot" "$target"
      else
        log "slot=$slot pid=$target still_alive_after_term; will_retry_without_sigkill"
      fi
    fi
  done

  write_status
  if [[ "$all_done" == 1 ]]; then
    log "complete all workers use runtime_barrier=$TARGET_RUNTIME_BARRIER worker_generation=$TARGET_WORKER_GENERATION"
    exit 0
  fi
  sleep "$INTERVAL_SECONDS"
done
