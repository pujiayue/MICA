#!/usr/bin/env bash
set -euo pipefail

GPU_INDEX="${1:?usage: run_durable_swe_lite_baseline_worker.sh GPU_INDEX PORT [WORKER_SLOT] [AGENT_SERVER_PORT]}"
PORT="${2:?usage: run_durable_swe_lite_baseline_worker.sh GPU_INDEX PORT [WORKER_SLOT] [AGENT_SERVER_PORT]}"
WORKER_SLOT="${3:-gpu$GPU_INDEX}"
AGENT_SERVER_PORT="${4:-$((18080 + GPU_INDEX))}"
[[ "$GPU_INDEX" =~ ^[01]$ ]]
[[ "$PORT" =~ ^[0-9]+$ ]]
[[ "$WORKER_SLOT" =~ ^gpu[01][a-z0-9_-]*$ ]]
[[ "$AGENT_SERVER_PORT" =~ ^[0-9]+$ ]]
REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:?EXP_ROOT is required}"
RUN_ID="${RUN_ID:?RUN_ID is required}"
MODEL_ALIAS="${MODEL_ALIAS:?MODEL_ALIAS is required}"
LLM_MODEL="${LLM_MODEL:-openai/$MODEL_ALIAS}"
MODEL_LABEL="${MODEL_LABEL:-$MODEL_ALIAS}"
MAX_ITERATIONS="${MAX_ITERATIONS:-500}"
EXPECTED_INSTANCES="${EXPECTED_INSTANCES:-300}"
MASTER_SELECT="${MASTER_SELECT:-$EXP_ROOT/preparation/select/swe_lite_full300.txt}"
[[ "$EXPECTED_INSTANCES" =~ ^[1-9][0-9]*$ ]]
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
STATE_ROOT="$RUN_ROOT/state"
WORKER_ROOT="$RUN_ROOT/workers/$WORKER_SLOT"
LLM_CONFIG="$RUN_ROOT/config/llm.gpu$GPU_INDEX.json"
BENCH="$REPO_ROOT/integrations/openhands-benchmarks"
STATUS="$WORKER_ROOT/worker.status"
OCI_ROOT="${OCI_ROOT:-/root/data/swebench_lite_official_images/.agent_prebuild_oci}"
RECORD_ROOT="$OCI_ROOT/records"
PERSIST_SCRIPT="$REPO_ROOT/scripts/persist_swebench_lite_agent_images.sh"
DOCKER_OPERATION_LOCK="${DOCKER_OPERATION_LOCK:-/root/data/mica_experiments/swebench_lite_prebuild/docker-operation.lock}"
DOCKER_RUNTIME_LOCK="${DOCKER_RUNTIME_LOCK:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock}"
DOCKER_RUNTIME_READY_DIR="${DOCKER_RUNTIME_READY_DIR:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-runtime-ready/$RUN_ID}"
DOCKER_RUNTIME_READY_FILE="$DOCKER_RUNTIME_READY_DIR/$WORKER_SLOT.ready"
EXPECTED_RUNTIME_WORKERS="${EXPECTED_RUNTIME_WORKERS:-4}"
MICA_SERIALIZE_BUILDKIT_RUNTIME="${MICA_SERIALIZE_BUILDKIT_RUNTIME:-1}"
DOCKER_PRIORITY_DIR="${DOCKER_PRIORITY_DIR:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-priority}"
DOCKER_PRIORITY_FILE="$DOCKER_PRIORITY_DIR/$WORKER_SLOT.wait"
PREBUILD_DEPS_ARCHIVE="${PREBUILD_DEPS_ARCHIVE:-/root/data/swebench_lite_official_images/.prebuild_dependencies/openhands_prebuild_dependencies_amd64.tar.gz}"
BUILDKIT_FRONTEND_IMAGE="${BUILDKIT_FRONTEND_IMAGE:-docker/dockerfile:1.7}"
MIN_RECORD_AGE_SECONDS="${MIN_RECORD_AGE_SECONDS:-120}"
KEEP_LOADED_CASE_IMAGES="${KEEP_LOADED_CASE_IMAGES:-1}"
WORKER_GENERATION="20260912-dind-generation-watch-v3"
CURRENT_CLAIM=""
CURRENT_SELECT=""
CURRENT_PREFIX=""
CURRENT_IMAGE=""
CURRENT_RUNTIME_LOCK_HELD=0
BOOT_ID="$(cat /proc/sys/kernel/random/boot_id)"

mkdir -p "$STATE_ROOT/claims" "$STATE_ROOT/done" "$STATE_ROOT/failed" \
  "$STATE_ROOT/failure_counts" "$WORKER_ROOT/logs" "$RUN_ROOT/cases" \
  "$DOCKER_PRIORITY_DIR" "$DOCKER_RUNTIME_READY_DIR"

# Replace any ready marker left by this lane's previous worker incarnation
# before opening the shared Docker-runtime lease.
rm -f "$DOCKER_RUNTIME_READY_FILE" "$DOCKER_RUNTIME_READY_FILE.tmp.$$"
exec 7>"$DOCKER_RUNTIME_LOCK"

request_docker_priority() {
  printf 'pid=%s\nboot_id=%s\nrequested_at=%s\n' \
    "$$" "$(cat /proc/sys/kernel/random/boot_id)" "$(date -Is)" \
    > "$DOCKER_PRIORITY_FILE.tmp"
  mv -f "$DOCKER_PRIORITY_FILE.tmp" "$DOCKER_PRIORITY_FILE"
}

clear_docker_priority() {
  rm -f "$DOCKER_PRIORITY_FILE" "$DOCKER_PRIORITY_FILE.tmp"
}

runtime_marker_is_live() {
  local marker="$1" marker_pid marker_boot
  [[ -s "$marker" ]] || return 1
  marker_pid="$(sed -n 's/^pid=//p' "$marker" | head -1)"
  marker_boot="$(sed -n 's/^boot_id=//p' "$marker" | head -1)"
  [[ "$marker_boot" == "$BOOT_ID" && "$marker_pid" =~ ^[0-9]+$ ]] && \
    kill -0 "$marker_pid" 2>/dev/null
}

runtime_ready_count() {
  local marker count=0
  for marker in "$DOCKER_RUNTIME_READY_DIR"/gpu*.ready; do
    [[ -e "$marker" ]] || continue
    if runtime_marker_is_live "$marker"; then
      count="$((count + 1))"
    else
      rm -f "$marker"
    fi
  done
  printf '%s\n' "$count"
}

runtime_target_workers() {
  local done_count failed_count remaining
  done_count="$(find "$STATE_ROOT/done" -mindepth 1 -maxdepth 1 -type f | wc -l)"
  failed_count="$(find "$STATE_ROOT/failed" -mindepth 1 -maxdepth 1 -type f | wc -l)"
  remaining="$((EXPECTED_INSTANCES - done_count - failed_count))"
  (( remaining >= 1 )) || remaining=1
  if (( remaining < EXPECTED_RUNTIME_WORKERS )); then
    printf '%s\n' "$remaining"
  else
    printf '%s\n' "$EXPECTED_RUNTIME_WORKERS"
  fi
}

publish_runtime_ready() {
  local instance_id="$1" image="$2"
  printf 'pid=%s\nboot_id=%s\ngpu=%s\nworker_slot=%s\ninstance_id=%s\nimage=%s\nready_at=%s\n' \
    "$$" "$BOOT_ID" "$GPU_INDEX" "$WORKER_SLOT" "$instance_id" "$image" "$(date -Is)" \
    > "$DOCKER_RUNTIME_READY_FILE.tmp.$$"
  mv -f "$DOCKER_RUNTIME_READY_FILE.tmp.$$" "$DOCKER_RUNTIME_READY_FILE"
}

release_runtime_batch() {
  rm -f "$DOCKER_RUNTIME_READY_FILE" "$DOCKER_RUNTIME_READY_FILE.tmp.$$"
  if (( CURRENT_RUNTIME_LOCK_HELD == 1 )); then
    flock -u 7 || true
    CURRENT_RUNTIME_LOCK_HELD=0
  fi
}

wait_for_runtime_batch() {
  local instance_id="$1" image="$2" ready target
  publish_runtime_ready "$instance_id" "$image"
  while [[ ! -e "$STATE_ROOT/STOP" ]]; do
    ready="$(runtime_ready_count)"
    target="$(runtime_target_workers)"
    if (( ready >= target )); then
      if (( MICA_SERIALIZE_BUILDKIT_RUNTIME == 1 )); then
        flock -x 7
      else
        flock -s 7
      fi
      # Recheck after taking the shared runtime lease. An exiting peer may
      # have removed its marker between the first check and this lock.
      ready="$(runtime_ready_count)"
      target="$(runtime_target_workers)"
      if (( ready >= target )); then
        if docker image inspect "$image" >/dev/null 2>&1; then
          CURRENT_RUNTIME_LOCK_HELD=1
          return 0
        fi
        # A DinD restart can erase all loaded images while leaving both
        # workers' ready markers intact. Never cross the batch barrier with
        # a marker that describes the previous daemon's image store.
        rm -f "$DOCKER_RUNTIME_READY_FILE" "$DOCKER_RUNTIME_READY_FILE.tmp.$$"
        flock -u 7
        printf '[%s] AGENT_OCI MISSING_AFTER_RUNTIME_RESET image=%s\n' \
          "$(date -Is)" "$image" >> "$WORKER_ROOT/image-lifecycle.log"
        write_status restoring \
          "instance_id=$instance_id\nimage=$image\nreason=image_missing_after_runtime_reset\n"
        if ! restore_case_image "$CURRENT_SELECT" "$CURRENT_PREFIX" "$image"; then
          sleep 15
        fi
        publish_runtime_ready "$instance_id" "$image"
        continue
      fi
      flock -u 7
    fi
    write_status waiting_runtime_batch \
      "instance_id=$instance_id\nimage=$image\nready_workers=$ready/$target\n"
    sleep 2
  done
  release_runtime_batch
  return 1
}

write_status() {
  local state="$1" detail="${2:-}"
  {
    printf 'updated_at=%s\nstate=%s\ngpu=%s\nworker_slot=%s\nport=%s\nagent_server_port=%s\nruntime_barrier_workers=%s\nexpected_instances=%s\nworker_generation=%s\npid=%s\n' \
      "$(date -Is)" "$state" "$GPU_INDEX" "$WORKER_SLOT" "$PORT" \
      "$AGENT_SERVER_PORT" "$EXPECTED_RUNTIME_WORKERS" "$EXPECTED_INSTANCES" \
      "$WORKER_GENERATION" "$$"
    printf '%b' "$detail"
  } > "$STATUS.tmp"
  mv -f "$STATUS.tmp" "$STATUS"
}

prefix_for_image() {
  local image="$1" tag
  tag="${image#*:}"
  if [[ "$tag" != *-sweb.eval.x86_64.*-source-minimal ]]; then
    return 1
  fi
  printf '%s\n' "${tag%%-sweb.eval.x86_64.*}"
}

prune_current_image() {
  if [[ -z "$CURRENT_SELECT" || -z "$CURRENT_PREFIX" ]]; then
    return 0
  fi
  if (( KEEP_LOADED_CASE_IMAGES == 1 )); then
    printf '[%s] AGENT_CACHE RETAINED image=%s reason=space-available-and-reuse\n' \
      "$(date -Is)" "$CURRENT_IMAGE" >> "$WORKER_ROOT/image-lifecycle.log"
    CURRENT_SELECT=""
    CURRENT_PREFIX=""
    CURRENT_IMAGE=""
    return 0
  fi
  flock -x 7
  request_docker_priority
  exec 8>"$DOCKER_OPERATION_LOCK"
  flock -x 8
  env IMAGE_TAG_PREFIX="$CURRENT_PREFIX" \
    "$PERSIST_SCRIPT" prune "$CURRENT_SELECT" 1 \
      >> "$WORKER_ROOT/image-lifecycle.log" 2>&1 || true
  flock -u 8
  exec 8>&-
  clear_docker_priority
  flock -u 7
  CURRENT_SELECT=""
  CURRENT_PREFIX=""
  CURRENT_IMAGE=""
}

cleanup() {
  release_runtime_batch || true
  prune_current_image || true
  clear_docker_priority
  if [[ -n "$CURRENT_CLAIM" && -f "$CURRENT_CLAIM" ]]; then
    rm -f "$CURRENT_CLAIM"
  fi
}

request_stop() {
  write_status stopping
  exit 0
}

trap cleanup EXIT
trap request_stop INT TERM

export MICA_RUNTIME_ROOT="$EXP_ROOT/runtime"
export MICA_DATA_ROOT="$EXP_ROOT/runtime/data"
export MICA_MODEL_ROOT="$EXP_ROOT/runtime/models"
export MICA_OUTPUT_ROOT="$EXP_ROOT/runtime/outputs"
export MICA_CACHE_ROOT="$EXP_ROOT/runtime/cache"
export MICA_LOG_ROOT="$EXP_ROOT/runtime/logs"
export MICA_PYTHON="${MICA_PYTHON:-/root/data/mica_runtime/venvs/mica-root/bin/python}"
source "$REPO_ROOT/scripts/repro/runtime_env.sh"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && export DOCKER_HOST="unix://$docker_socket"
fi
export DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
export MICA_DOCKER_HOST="${DOCKER_HOST:-}"
export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENHANDS_BUILDKIT_CACHE_MODE=off OPENHANDS_SUPPRESS_BANNER=1
export OPENHANDS_DISABLE_AGENT_SKILLS=1
export OPENHANDS_DOCKER_START_LOCK="$DOCKER_OPERATION_LOCK"
export OPENHANDS_USE_BUILDKIT_WORKSPACE=1
export OPENHANDS_BUILDKIT_PORT="$AGENT_SERVER_PORT"
export OPENHANDS_BUILDKIT_DOCKERFILE="$REPO_ROOT/scripts/Dockerfile.buildkit-agent-server"
export OPENHANDS_BUILDKIT_CONTEXT="$REPO_ROOT/scripts"
export OPENHANDS_BUILDKIT_LOG_DIR="$WORKER_ROOT/logs/buildkit"
export LITELLM_LOCAL_MODEL_COST_MAP=true
export MICA_LLM_API_KEY=token-mica
export MICA_LLM_MODEL="$LLM_MODEL"
export MICA_LLM_CUSTOM_TOKENIZER="$MODEL_ALIAS"
export MICA_EXPERIMENT_COMMAND="benchmarks.swebench.run_infer base durable-rolling"
WORKSPACE_LLM_HOST_IP="$(cat "$RUN_ROOT/services/vllm-sidecar-proxies/host-ip")"
export MICA_LLM_BASE_URL="http://$WORKSPACE_LLM_HOST_IP:$((8110 + GPU_INDEX))/v1"

test -s "$MASTER_SELECT"
test "$(grep -cve '^[[:space:]]*$' "$MASTER_SELECT")" -eq "$EXPECTED_INSTANCES"
test -s "$LLM_CONFIG"
test "$MAX_ITERATIONS" -eq 500
ln -sfn "$REPO_ROOT/data/swebench_lite_tasks.json" "$BENCH/swebench_lite_tasks_local.json"

# Fail before restoring a multi-gigabyte case image if the unpacked benchmark
# release and its vendored SDK have drifted out of import compatibility.
(
  cd "$BENCH"
  "$BENCH/.venv/bin/python" -c \
    'from benchmarks.swebench.run_infer import SWEBenchEvaluation'
)

validate_protocol() {
  "$MICA_PYTHON" - "$LLM_CONFIG" <<'PY'
import json
import sys

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
expected = {
    "temperature": 1.0,
    "top_p": 0.95,
    "max_output_tokens": 8192,
    "timeout": 900,
    "reasoning_effort": "high",
}
for key, value in expected.items():
    if cfg.get(key) != value:
        raise SystemExit(f"protocol mismatch: {key}={cfg.get(key)!r}, expected {value!r}")
if "top_k" in cfg:
    raise SystemExit("protocol mismatch: top_k must be unset")
PY
}

health_ok() {
  curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$PORT/health" >/dev/null
}

ensure_dind_runtime_dependencies() {
  local rc=0 daemon_id
  if docker info >/dev/null 2>&1 && \
     docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  [[ -s "$PREBUILD_DEPS_ARCHIVE" ]] || return 1
  # Never load a multi-gigabyte archive while either BuildKit-backed agent
  # server is active. Both GPU workers hold this lock in shared mode while
  # running and take it exclusively for Docker image mutations.
  flock -x 7
  request_docker_priority
  exec 8>"$DOCKER_OPERATION_LOCK"
  flock -x 8
  if ! docker info >/dev/null 2>&1; then
    rc=1
  elif ! docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1; then
    printf '[%s] DIND_DEPENDENCY_RESTORE image=%s archive=%s\n' \
      "$(date -Is)" "$BUILDKIT_FRONTEND_IMAGE" "$PREBUILD_DEPS_ARCHIVE" \
      >> "$WORKER_ROOT/image-lifecycle.log"
    docker load -i "$PREBUILD_DEPS_ARCHIVE" \
      >> "$WORKER_ROOT/image-lifecycle.log" 2>&1 || rc=$?
  fi
  if (( rc == 0 )); then
    docker image inspect "$BUILDKIT_FRONTEND_IMAGE" >/dev/null 2>&1 || rc=1
  fi
  daemon_id="$(docker info --format '{{.ID}}' 2>/dev/null || true)"
  printf '[%s] DIND_DEPENDENCY_STATE daemon=%s image=%s rc=%s\n' \
    "$(date -Is)" "${daemon_id:-unavailable}" "$BUILDKIT_FRONTEND_IMAGE" "$rc" \
    >> "$WORKER_ROOT/image-lifecycle.log"
  flock -u 8
  exec 8>&-
  clear_docker_priority
  flock -u 7
  return "$rc"
}

claim_next_case() {
  local instance_id record image prefix claim now claim_mtime claim_pid claim_boot
  local boot_id
  boot_id="$(cat /proc/sys/kernel/random/boot_id)"
  exec 9>"$STATE_ROOT/queue.lock"
  flock -x 9
  while IFS= read -r instance_id; do
    [[ -n "$instance_id" ]] || continue
    [[ ! -e "$STATE_ROOT/done/$instance_id" ]] || continue
    [[ ! -e "$STATE_ROOT/failed/$instance_id" ]] || continue
    record="$RECORD_ROOT/$instance_id.digest"
    [[ -s "$record" ]] || continue
    now="$(date +%s)"
    record_mtime="$(stat -c %Y "$record" 2>/dev/null || printf '%s' "$now")"
    (( now - record_mtime >= MIN_RECORD_AGE_SECONDS )) || continue
    claim="$STATE_ROOT/claims/$instance_id"
    if [[ -e "$claim" ]]; then
      claim_mtime="$(stat -c %Y "$claim" 2>/dev/null || printf '%s' "$now")"
      claim_pid="$(sed -n 's/^pid=//p' "$claim" | head -1)"
      claim_boot="$(sed -n 's/^boot_id=//p' "$claim" | head -1)"
      if [[ "$claim_boot" == "$boot_id" && "$claim_pid" =~ ^[0-9]+$ ]] && \
         kill -0 "$claim_pid" 2>/dev/null && (( now - claim_mtime < 43200 )); then
        continue
      fi
      rm -f "$claim"
    fi
    image="$(awk 'NR == 1 {print $2}' "$record")"
    [[ -n "$image" ]] || continue
    prefix="$(prefix_for_image "$image")" || continue
    printf 'instance_id=%s\ngpu=%s\nworker_slot=%s\npid=%s\nboot_id=%s\nclaimed_at=%s\nimage=%s\nprefix=%s\n' \
      "$instance_id" "$GPU_INDEX" "$WORKER_SLOT" "$$" "$boot_id" \
      "$(date -Is)" "$image" "$prefix" > "$claim"
    printf '%s\t%s\t%s\n' "$instance_id" "$image" "$prefix"
    flock -u 9
    exec 9>&-
    return 0
  done < "$MASTER_SELECT"
  flock -u 9
  exec 9>&-
  return 1
}

restore_case_image() {
  local select_file="$1" prefix="$2" image="$3" rc=0
  # A retained image needs no mutating Docker operation.  Skipping the
  # exclusive runtime lease here lets a retry join a peer that is already
  # running under the shared lease instead of idling its GPU until that case
  # finishes.
  if docker image inspect "$image" >/dev/null 2>&1; then
    printf '[%s] AGENT_OCI ALREADY_LOADED image=%s\n' \
      "$(date -Is)" "$image" >> "$WORKER_ROOT/image-lifecycle.log"
    return 0
  fi
  request_docker_priority
  # Recheck after publishing priority: a peer may have loaded the same image
  # while this lane was selecting its next case.
  if docker image inspect "$image" >/dev/null 2>&1; then
    printf '[%s] AGENT_OCI ALREADY_LOADED_AFTER_WAIT image=%s\n' \
      "$(date -Is)" "$image" >> "$WORKER_ROOT/image-lifecycle.log"
  else
    # OCI-to-tar preparation is read-only with respect to DinD, so it can run
    # in parallel and overlap peers' active BuildKit/tool phases. The persist
    # helper serializes docker load through the mutation lock. Strictly
    # blocking all active runtimes is an opt-in compatibility mode; the normal
    # path permits a serialized import while an unrelated agent stays active.
    env IMAGE_TAG_PREFIX="$prefix" \
      RESTORE_MANAGE_LOCKS=1 \
      RESTORE_BLOCK_ACTIVE_RUNTIME=1 \
      RESTORE_RUNTIME_LOCK="$DOCKER_RUNTIME_LOCK" \
      RESTORE_OPERATION_LOCK="$DOCKER_OPERATION_LOCK" \
      "$PERSIST_SCRIPT" restore "$select_file" 1 \
        >> "$WORKER_ROOT/image-lifecycle.log" 2>&1 || rc=$?
  fi
  if (( rc == 0 )); then
    docker image inspect "$image" >/dev/null 2>&1 || rc=$?
  fi
  clear_docker_priority
  return "$rc"
}

record_state() {
  local attempt_root="$1" instance_id="$2"
  "$MICA_PYTHON" - "$attempt_root" "$instance_id" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
instance_id = sys.argv[2]
records = []
for path in sorted(root.glob("generation/**/output*.jsonl")):
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("instance_id") == instance_id:
            records.append(value)
if not records:
    print("missing")
elif records[-1].get("error") is None:
    print("ok")
else:
    print("error")
PY
}

write_status starting "model=$MODEL_LABEL\n"
while [[ ! -e "$STATE_ROOT/STOP" ]]; do
  validate_protocol
  if ! health_ok; then
    write_status waiting_model "reason=model_server_unhealthy\n"
    sleep 15
    continue
  fi
  if ! ensure_dind_runtime_dependencies; then
    write_status waiting_docker_dependency \
      "reason=missing_or_unrestorable_$BUILDKIT_FRONTEND_IMAGE\n"
    sleep 15
    continue
  fi

  done_count="$(find "$STATE_ROOT/done" -mindepth 1 -maxdepth 1 -type f | wc -l)"
  failed_count="$(find "$STATE_ROOT/failed" -mindepth 1 -maxdepth 1 -type f | wc -l)"
  if (( done_count + failed_count >= EXPECTED_INSTANCES )); then
    write_status complete "done=$done_count\nfailed=$failed_count\n"
    exit 0
  fi

  claim_row="$(claim_next_case || true)"
  if [[ -z "$claim_row" ]]; then
    durable_count="$(find "$RECORD_ROOT" -maxdepth 1 -type f -name '*.digest' | wc -l)"
    write_status waiting_image \
      "done=$done_count\nfailed=$failed_count\ndurable_images=$durable_count\n"
    sleep 20
    continue
  fi
  IFS=$'\t' read -r instance_id image prefix <<< "$claim_row"
  CURRENT_CLAIM="$STATE_ROOT/claims/$instance_id"
  CURRENT_IMAGE="$image"
  CURRENT_PREFIX="$prefix"
  case_root="$RUN_ROOT/cases/$instance_id"
  mkdir -p "$case_root"
  attempt_seq="$(( $(find "$case_root" -mindepth 1 -maxdepth 1 -type d -name 'attempt-*' | wc -l) + 1 ))"
  attempt_root="$case_root/attempt-$attempt_seq"
  mkdir -p "$attempt_root/generation"
  CURRENT_SELECT="$attempt_root/select.txt"
  printf '%s\n' "$instance_id" > "$CURRENT_SELECT"
  write_status restoring \
    "instance_id=$instance_id\nattempt=$attempt_seq\nimage=$image\n"

  if ! restore_case_image "$CURRENT_SELECT" "$prefix" "$image"; then
    printf 'restore_failed_at=%s\nimage=%s\n' "$(date -Is)" "$image" \
      > "$attempt_root/restore-failed.status"
    rm -f "$CURRENT_CLAIM"
    CURRENT_CLAIM=""
    CURRENT_SELECT=""
    CURRENT_PREFIX=""
    CURRENT_IMAGE=""
    sleep 15
    continue
  fi

  # Wait until the currently claimed batch is ready, then let its BuildKit
  # agent sessions run together. Later serialized imports may join the live
  # batch so a single long case cannot strand the other GPU.
  if ! wait_for_runtime_batch "$instance_id" "$image"; then
    break
  fi
  if ! health_ok; then
    release_runtime_batch
    write_status waiting_model "reason=model_server_unhealthy_after_batch_ready\n"
    rm -f "$CURRENT_CLAIM"
    CURRENT_CLAIM=""
    prune_current_image
    sleep 15
    continue
  fi

  validate_protocol
  write_status running \
    "instance_id=$instance_id\nattempt=$attempt_seq\nimage=$image\nmax_iterations=$MAX_ITERATIONS\n"
  rc=0
  run_daemon_id="$(docker info --format '{{.ID}}' 2>/dev/null || true)"
  [[ -n "$run_daemon_id" ]] || {
    release_runtime_batch
    write_status waiting_docker_dependency \
      "instance_id=$instance_id\nreason=dind_unavailable_before_run\n"
    rm -f "$CURRENT_CLAIM"
    CURRENT_CLAIM=""
    sleep 15
    continue
  }
  (
    cd "$BENCH"
    export IMAGE_TAG_PREFIX="$prefix"
    exec "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer \
      "$LLM_CONFIG" \
      --workspace docker \
      --num-workers 1 \
      --n-critic-runs 1 \
      --max-retries 0 \
      --select "$CURRENT_SELECT" \
      --output-dir "$attempt_root/generation" \
      --note "$RUN_ID-$WORKER_SLOT-$instance_id-attempt$attempt_seq" \
      --max-iterations "$MAX_ITERATIONS" \
      --dataset swebench_lite_tasks_local.json \
      --split test \
      --critic finish_with_production_patch \
      --enable-condenser \
      --condenser-max-size 240 \
      --condenser-keep-first 2
  ) > "$attempt_root/run.log" 2>&1 &
  infer_pid=$!
  while kill -0 "$infer_pid" 2>/dev/null; do
    sleep 5
    current_daemon_id="$(docker info --format '{{.ID}}' 2>/dev/null || true)"
    if [[ -z "$current_daemon_id" || "$current_daemon_id" != "$run_daemon_id" ]]; then
      printf 'detected_at=%s\nreason=dind_daemon_changed\nbefore=%s\nafter=%s\npolicy=retry_without_consuming_case_failure_budget\n' \
        "$(date -Is)" "$run_daemon_id" "${current_daemon_id:-unavailable}" \
        > "$attempt_root/watchdog-infra-retry.status"
      pkill -TERM -P "$infer_pid" 2>/dev/null || true
      kill -TERM "$infer_pid" 2>/dev/null || true
      sleep 2
      pkill -KILL -P "$infer_pid" 2>/dev/null || true
      kill -KILL "$infer_pid" 2>/dev/null || true
      break
    fi
  done
  if wait "$infer_pid"; then
    rc=0
  else
    rc=$?
  fi

  state="$(record_state "$attempt_root" "$instance_id")"
  infra_healthy=true
  health_ok || infra_healthy=false
  docker image inspect "$image" >/dev/null 2>&1 || infra_healthy=false
  # The host watchdog writes this marker before terminating a run whose
  # BuildKit-backed agent server disappeared (for example after a DinD
  # restart).  Such a retry is infrastructure recovery, not a model/case
  # failure, so it must not consume the three-attempt experiment budget.
  if [[ -s "$attempt_root/watchdog-infra-retry.status" ]]; then
    infra_healthy=false
  fi
  if grep -qE \
      'BuildKit agent-server process exited during startup|failed to resolve source metadata for docker\.io/docker/dockerfile:1\.7|failed to do request: Head .*dockerfile/manifests/1\.7|failed to receive status: rpc error: code = Unavailable|error reading from server: EOF' \
      "$attempt_root/run.log"; then
    infra_healthy=false
    printf 'detected_at=%s\nreason=buildkit_or_dind_runtime_dependency_failure\npolicy=retry_without_consuming_case_failure_budget\n' \
      "$(date -Is)" > "$attempt_root/automatic-infra-retry.status"
  fi
  if grep -qE \
      'httpx\.ConnectError: \[Errno 111\] Connection refused|httpcore\.ConnectError: \[Errno 111\] Connection refused' \
      "$attempt_root/run.log"; then
    infra_healthy=false
    printf 'detected_at=%s\nreason=agent_server_connection_refused\npolicy=retry_without_consuming_case_failure_budget\n' \
      "$(date -Is)" > "$attempt_root/automatic-infra-retry.status"
  fi
  if [[ "$state" == missing ]] && \
     grep -qE 'ModuleNotFoundError|ImportError|Engine core initialization failed' \
       "$attempt_root/run.log"; then
    infra_healthy=false
  fi
  if grep -qE \
      "cp: cannot create regular file '/workspace/.*': Permission denied" \
      "$attempt_root/run.log"; then
    infra_healthy=false
    printf 'detected_at=%s\nreason=buildkit_workspace_copy_permission_failure\npolicy=retry_without_consuming_case_failure_budget\n' \
      "$(date -Is)" > "$attempt_root/automatic-infra-retry.status"
  fi
  release_runtime_batch
  prune_current_image

  if (( rc == 0 )) && [[ "$state" == ok ]]; then
    printf 'instance_id=%s\ngpu=%s\nworker_slot=%s\nattempt=%s\nfinished_at=%s\noutput=%s\nimage=%s\n' \
      "$instance_id" "$GPU_INDEX" "$WORKER_SLOT" "$attempt_seq" \
      "$(date -Is)" "$attempt_root" "$image" \
      > "$STATE_ROOT/done/$instance_id"
    rm -f "$STATE_ROOT/failure_counts/$instance_id"
    rm -f "$CURRENT_CLAIM"
    CURRENT_CLAIM=""
    continue
  fi

  failure_file="$STATE_ROOT/failure_counts/$instance_id"
  failures="$(cat "$failure_file" 2>/dev/null || printf '0')"
  if [[ "$infra_healthy" == true ]]; then
    failures="$((failures + 1))"
    printf '%s\n' "$failures" > "$failure_file"
  fi
  if (( failures >= 3 )); then
    printf 'instance_id=%s\ngpu=%s\nworker_slot=%s\nattempt=%s\nfailed_at=%s\nrc=%s\nrecord_state=%s\noutput=%s\nimage=%s\n' \
      "$instance_id" "$GPU_INDEX" "$WORKER_SLOT" "$attempt_seq" \
      "$(date -Is)" "$rc" "$state" "$attempt_root" "$image" \
      > "$STATE_ROOT/failed/$instance_id"
  fi
  rm -f "$CURRENT_CLAIM"
  CURRENT_CLAIM=""
  sleep 10
done

write_status stopped
