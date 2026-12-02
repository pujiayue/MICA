#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-base-seed20260727}"
ROLLING_STATUS="/root/data/mica_experiments/swebench_lite_prebuild/rolling_supervisor.status"
STATUS="$EXP_ROOT/baseline/$RUN_ID/auto-launch.status"
LOG="$EXP_ROOT/baseline/$RUN_ID/auto-launch.log"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"

mkdir -p "$(dirname "$STATUS")"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"
}

write_status() {
  printf 'updated_at=%s\nstate=%s\nnote=%s\n' "$(date -Is)" "$1" "${2:-}" > "$STATUS"
}

log "Auto-launch gate started; it will not touch Docker before prebuild is complete"
while true; do
  if [[ -s "$EXP_ROOT/baseline/$RUN_ID/launched.marker" ]]; then
    write_status launched "marker already exists"
    log "Baseline is already launched"
    exit 0
  fi
  prebuild_state="$(sed -n 's/^state=//p' "$ROLLING_STATUS" 2>/dev/null | tail -1)"
  if [[ "$prebuild_state" != complete ]]; then
    write_status waiting_for_prebuild "state=${prebuild_state:-missing}"
    sleep "$INTERVAL_SECONDS"
    continue
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    write_status waiting_for_gpu "prebuild complete; no GPU detected"
    sleep "$INTERVAL_SECONDS"
    continue
  fi
  install_pid="$(cat "$EXP_ROOT/preparation/serve-env-install.pid" 2>/dev/null || true)"
  if [[ -n "$install_pid" ]] && kill -0 "$install_pid" 2>/dev/null; then
    write_status waiting_for_serve_env "pid=$install_pid"
    sleep "$INTERVAL_SECONDS"
    continue
  fi

  write_status launching "prebuild and GPU gates passed"
  log "Prebuild complete and GPUs detected; invoking fail-closed formal launcher"
  if "$REPO_ROOT/scripts/launch_gptoss20b_full300_baseline.sh"; then
    write_status launched "formal launcher succeeded"
    log "Formal baseline launcher succeeded"
    exit 0
  fi
  rc=$?
  write_status launch_retry "launcher rc=$rc; retrying in 300 seconds"
  log "Formal launcher returned rc=$rc; retrying after cooldown"
  sleep 300
done
