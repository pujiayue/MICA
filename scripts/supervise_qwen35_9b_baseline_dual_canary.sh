#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/qwen35_9b_swe_lite_full300/current}"
RUN_ID="${RUN_ID:-qwen35-9b-swe-lite-baseline-completion-20260912}"
EXPECTED_INSTANCES="${EXPECTED_INSTANCES:-7}"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
STATE_ROOT="$RUN_ROOT/state"
LAUNCHER="$REPO_ROOT/scripts/launch_qwen35_9b_durable_baseline_completion.sh"
RUNTIME_READY_ROOT="/root/data/mica_experiments/swebench_lite_prebuild/baseline-runtime-ready/$RUN_ID"
MARKER="$STATE_ROOT/ENABLE_DUAL_BUILDKIT"
RESERVE_GPU0_MARKER="$STATE_ROOT/RESERVE_GPU0_FOR_AGENTTRACER"
FAILURE="$STATE_ROOT/DUAL_CANARY_FAILED.status"
SUCCESS="$STATE_ROOT/DUAL_CANARY_SUCCESS.status"
TRIGGER_DONE="$STATE_ROOT/done/django__django-14667"
TRIGGER_FAILED="$STATE_ROOT/failed/django__django-14667"
STATUS="$EXP_ROOT/dual-buildkit-canary.status"
LOG="$EXP_ROOT/dual-buildkit-canary.log"
LOCK="$EXP_ROOT/dual-buildkit-canary.lock"

mkdir -p "$STATE_ROOT/done" "$STATE_ROOT/claims" "$RUNTIME_READY_ROOT" "$(dirname "$STATUS")"
if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && export DOCKER_HOST="unix://$docker_socket"
fi
export DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
exec 9>"$LOCK"
flock -n 9 || exit 0

log() {
  printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG"
}

done_count() {
  find "$STATE_ROOT/done" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

failed_count() {
  find "$STATE_ROOT/failed" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

settled_count() {
  printf '%s\n' "$(( $(done_count) + $(failed_count) ))"
}

dind_id() {
  docker info --format '{{.ID}}' 2>/dev/null || true
}

write_status() {
  local state="$1"
  local note="$2"
  local id="${3:-$(dind_id)}"
  printf 'updated_at=%s\nstate=%s\nnote=%s\ndone=%s\nfailed=%s\nsettled=%s/%s\ndind_id=%s\nmarker=%s\n' \
    "$(date -Is)" "$state" "$note" "$(done_count)" "$(failed_count)" \
    "$(settled_count)" "$EXPECTED_INSTANCES" \
    "${id:-unavailable}" "$([[ -e "$MARKER" ]] && echo present || echo absent)" > "$STATUS"
}

stop_baseline_workers() {
  local gpu pid pgid
  for gpu in 0 1; do
    pid="$(cat "$RUN_ROOT/workers/gpu$gpu/worker.pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && \
       ps -p "$pid" -o args= | grep -Fq 'run_qwen35_9b_durable_baseline_worker.sh'; then
      pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"
      if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
        kill -TERM -- "-$pgid" 2>/dev/null || true
      else
        kill -TERM "$pid" 2>/dev/null || true
      fi
    fi
  done
  for _ in $(seq 1 20); do
    local alive=0
    for gpu in 0 1; do
      pid="$(cat "$RUN_ROOT/workers/gpu$gpu/worker.pid" 2>/dev/null || true)"
      [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && alive=1
    done
    (( alive == 0 )) && break
    sleep 1
  done
  for gpu in 0 1; do
    pid="$(cat "$RUN_ROOT/workers/gpu$gpu/worker.pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && \
       ps -p "$pid" -o args= | grep -Fq 'run_qwen35_9b_durable_baseline_worker.sh'; then
      pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"
      if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
        kill -KILL -- "-$pgid" 2>/dev/null || true
      else
        kill -KILL "$pid" 2>/dev/null || true
      fi
    fi
  done
  find "$STATE_ROOT/claims" -mindepth 1 -maxdepth 1 -type f -delete 2>/dev/null || true
  find "$RUNTIME_READY_ROOT" -mindepth 1 -maxdepth 1 -type f -delete 2>/dev/null || true
}

[[ -x "$LAUNCHER" ]]
if [[ -e "$RESERVE_GPU0_MARKER" ]]; then
  write_status gpu0_reserved 'Baseline retries are pinned to GPU1 while GPU0 runs AgentTracer.'
  exit 0
fi
if [[ -s "$FAILURE" ]]; then
  rm -f "$MARKER"
  write_status fallback_single 'Earlier dual BuildKit canary failed; stable single worker remains selected.'
  exit 0
fi

if (( $(settled_count) >= EXPECTED_INSTANCES )); then
  write_status complete 'Baseline completion subset is complete.'
  exit 0
fi

# Never interrupt the long-running case that was already in flight when this
# controlled experiment was requested. The next cases are the canary pair.
while [[ ! -e "$TRIGGER_DONE" && ! -e "$TRIGGER_FAILED" ]] && \
      (( $(settled_count) < EXPECTED_INSTANCES )); do
  write_status waiting_current_case 'Waiting for django__django-14667 to finish without interruption.'
  sleep 10
done

if (( $(settled_count) >= EXPECTED_INSTANCES )); then
  write_status complete 'Baseline completion subset finished before the dual canary was needed.'
  exit 0
fi

if [[ ! -e "$MARKER" ]]; then
  initial_id="$(dind_id)"
  if [[ -z "$initial_id" ]]; then
    write_status waiting_dind 'DinD is temporarily unavailable; the normal supervisor will repair it.' unavailable
    exit 0
  fi
  write_status transitioning 'Current case finished; switching subsequent baseline cases to two workers.' "$initial_id"
  tmp="$MARKER.tmp.$$"
  printf 'enabled_at=%s\ndind_id=%s\nstrategy=two_workers_shared_buildkit_with_automatic_fallback\n' \
    "$(date -Is)" "$initial_id" > "$tmp"
  mv "$tmp" "$MARKER"
  stop_baseline_workers
  log "dual canary enabled dind_id=$initial_id settled=$(settled_count)/$EXPECTED_INSTANCES"
  bash "$LAUNCHER" >> "$LOG" 2>&1
else
  initial_id="$(sed -n 's/^dind_id=//p' "$MARKER" | head -1)"
  [[ -n "$initial_id" ]] || initial_id="$(dind_id)"
fi

write_status dual_running 'Two baseline workers selected; monitoring DinD identity every five seconds.' "$initial_id"
while (( $(settled_count) < EXPECTED_INSTANCES )); do
  current_id="$(dind_id)"
  if [[ -z "$current_id" || "$current_id" != "$initial_id" ]]; then
    printf 'failed_at=%s\nexpected_dind_id=%s\nobserved_dind_id=%s\naction=automatic_fallback_to_single_worker\n' \
      "$(date -Is)" "$initial_id" "${current_id:-unavailable}" > "$FAILURE"
    log "DinD reset detected expected=$initial_id observed=${current_id:-unavailable}; falling back"
    rm -f "$MARKER"
    stop_baseline_workers
    bash "$LAUNCHER" >> "$LOG" 2>&1 || true
    write_status fallback_single 'DinD changed during the dual canary; safely downgraded to one worker.' "${current_id:-unavailable}"
    exit 0
  fi
  write_status dual_running 'Two baseline workers selected; monitoring DinD identity every five seconds.' "$initial_id"
  sleep 5
done

printf 'completed_at=%s\ndind_id=%s\nresult=dual_canary_stable\n' \
  "$(date -Is)" "$initial_id" > "$SUCCESS"
write_status complete 'Baseline completion subset finished with the dual-worker strategy.' "$initial_id"
log "dual canary completed successfully dind_id=$initial_id"
