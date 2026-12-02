#!/usr/bin/env bash
set -euo pipefail

GPU_INDEX="${1:?usage: run_gptoss20b_pure_act_rolling_worker.sh GPU_INDEX PORT}"
PORT="${2:?usage: run_gptoss20b_pure_act_rolling_worker.sh GPU_INDEX PORT}"
REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-pure-act-rolling-seed20260727}"
IMAGE_PREFIX="${IMAGE_PREFIX:-unknown-9e7aeb6}"
MASTER_SELECT="${MASTER_SELECT:-$EXP_ROOT/preparation/select/swe_lite_full300.txt}"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
STATE_ROOT="$RUN_ROOT/state"
WORKER_ROOT="$RUN_ROOT/workers/gpu$GPU_INDEX"
LLM_CONFIG="$RUN_ROOT/config/llm.gpu$GPU_INDEX.json"
BENCH="$REPO_ROOT/integrations/openhands-benchmarks"
STATUS="$WORKER_ROOT/worker.status"
CURRENT_CLAIM=""

mkdir -p "$STATE_ROOT/claims" "$STATE_ROOT/done" "$STATE_ROOT/failed" \
  "$STATE_ROOT/failure_counts" "$WORKER_ROOT/logs" "$RUN_ROOT/cases"

cleanup() {
  if [[ -n "$CURRENT_CLAIM" && -f "$CURRENT_CLAIM" ]]; then
    rm -f "$CURRENT_CLAIM"
  fi
}
request_stop() {
  cleanup
  exit 0
}
trap cleanup EXIT
trap request_stop INT TERM

write_status() {
  local state="$1"
  local detail="${2:-}"
  printf 'updated_at=%s\nstate=%s\ngpu=%s\nport=%s\npid=%s\n%s' \
    "$(date -Is)" "$state" "$GPU_INDEX" "$PORT" "$$" "$detail" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}

export MICA_RUNTIME_ROOT="$EXP_ROOT/runtime"
export MICA_DATA_ROOT="$EXP_ROOT/runtime/data"
export MICA_MODEL_ROOT="$EXP_ROOT/runtime/models"
export MICA_OUTPUT_ROOT="$EXP_ROOT/runtime/outputs"
export MICA_CACHE_ROOT="$EXP_ROOT/runtime/cache"
export MICA_LOG_ROOT="$EXP_ROOT/runtime/logs"
export MICA_PYTHON="$REPO_ROOT/.venv/bin/python"
source "$REPO_ROOT/scripts/repro/runtime_env.sh"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && export DOCKER_HOST="unix://$docker_socket"
fi
export MICA_DOCKER_HOST="${DOCKER_HOST:-}"
export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENHANDS_BUILDKIT_CACHE_MODE=off OPENHANDS_SUPPRESS_BANNER=1
export OPENHANDS_DISABLE_AGENT_SKILLS=1
export OPENHANDS_DOCKER_START_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/docker-operation.lock
export OPENHANDS_USE_BUILDKIT_WORKSPACE=1
export OPENHANDS_BUILDKIT_PORT="$((18080 + GPU_INDEX))"
export OPENHANDS_BUILDKIT_DOCKERFILE="$REPO_ROOT/scripts/Dockerfile.buildkit-agent-server"
export OPENHANDS_BUILDKIT_CONTEXT="$REPO_ROOT/scripts"
export OPENHANDS_BUILDKIT_LOG_DIR="$WORKER_ROOT/logs/buildkit"
export LITELLM_LOCAL_MODEL_COST_MAP=true IMAGE_TAG_PREFIX="$IMAGE_PREFIX"
WORKSPACE_LLM_HOST_IP="$(cat "$RUN_ROOT/services/vllm-sidecar-proxies/host-ip")"
export MICA_LLM_BASE_URL="http://$WORKSPACE_LLM_HOST_IP:$((8110 + GPU_INDEX))/v1"
export MICA_LLM_API_KEY=token-mica
export MICA_LLM_MODEL="openai//root/data/gpt-oss-20b"
export MICA_EXPERIMENT_COMMAND="benchmarks.swebench.run_infer pure-act rolling"

test -s "$MASTER_SELECT"
test "$(grep -cve '^[[:space:]]*$' "$MASTER_SELECT")" -eq 300
test -s "$LLM_CONFIG"
ln -sfn "$REPO_ROOT/data/swebench_lite_tasks.json" "$BENCH/swebench_lite_tasks_local.json"

health_ok() {
  curl -fsS --max-time 3 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$PORT/health" >/dev/null
}

agent_image_for() {
  local instance_id="$1"
  local custom_tag="sweb.eval.x86_64.${instance_id//__/_1776_}"
  printf 'ghcr.io/openhands/eval-agent-server:%s-%s-source-minimal\n' \
    "$IMAGE_PREFIX" "$custom_tag"
}

claim_next_case() {
  local instance_id image claim now
  exec 9>"$STATE_ROOT/queue.lock"
  flock -x 9
  while IFS= read -r instance_id; do
    [[ -n "$instance_id" ]] || continue
    [[ ! -e "$STATE_ROOT/done/$instance_id" ]] || continue
    [[ ! -e "$STATE_ROOT/failed/$instance_id" ]] || continue
    claim="$STATE_ROOT/claims/$instance_id"
    if [[ -e "$claim" ]]; then
      now=$(date +%s)
      claim_mtime=$(stat -c %Y "$claim" 2>/dev/null || printf '%s' "$now")
      if (( now - claim_mtime < 43200 )); then
        continue
      fi
      rm -f "$claim"
    fi
    image="$(agent_image_for "$instance_id")"
    docker image inspect "$image" >/dev/null 2>&1 || continue
    printf 'instance_id=%s\ngpu=%s\npid=%s\nclaimed_at=%s\nimage=%s\n' \
      "$instance_id" "$GPU_INDEX" "$$" "$(date -Is)" "$image" > "$claim"
    printf '%s\n' "$instance_id"
    flock -u 9
    exec 9>&-
    return 0
  done < "$MASTER_SELECT"
  flock -u 9
  exec 9>&-
  return 1
}

record_state() {
  local attempt_root="$1"
  local instance_id="$2"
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
            records.append((path, value))
if not records:
    print("missing")
elif records[-1][1].get("error") is None:
    print("ok")
else:
    print("error")
PY
}

write_status starting
while [[ ! -e "$STATE_ROOT/STOP" ]]; do
  if ! health_ok; then
    write_status waiting_model "reason=model_server_unhealthy\n"
    sleep 15
    continue
  fi

  done_count=$(find "$STATE_ROOT/done" -mindepth 1 -maxdepth 1 -type f | wc -l)
  failed_count=$(find "$STATE_ROOT/failed" -mindepth 1 -maxdepth 1 -type f | wc -l)
  if (( done_count + failed_count >= 300 )); then
    write_status complete "done=$done_count\nfailed=$failed_count\n"
    exit 0
  fi

  if ! instance_id="$(claim_next_case)"; then
    available_count=$(docker images --format '{{.Repository}}:{{.Tag}}' | \
      grep -c "^ghcr.io/openhands/eval-agent-server:${IMAGE_PREFIX}-" || true)
    write_status waiting_image \
      "done=$done_count\nfailed=$failed_count\navailable_images=$available_count\n"
    sleep 20
    continue
  fi

  CURRENT_CLAIM="$STATE_ROOT/claims/$instance_id"
  image="$(agent_image_for "$instance_id")"
  case_root="$RUN_ROOT/cases/$instance_id"
  mkdir -p "$case_root"
  attempt_seq=$(( $(find "$case_root" -mindepth 1 -maxdepth 1 -type d -name 'attempt-*' | wc -l) + 1 ))
  attempt_root="$case_root/attempt-$attempt_seq"
  mkdir -p "$attempt_root/generation"
  printf '%s\n' "$instance_id" > "$attempt_root/select.txt"
  write_status running \
    "instance_id=$instance_id\nattempt=$attempt_seq\nimage=$image\n"

  rc=0
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer \
      "$LLM_CONFIG" \
      --workspace docker \
      --num-workers 1 \
      --n-critic-runs 1 \
      --max-retries 0 \
      --select "$attempt_root/select.txt" \
      --output-dir "$attempt_root/generation" \
      --note "$RUN_ID-gpu$GPU_INDEX-$instance_id-attempt$attempt_seq" \
      --max-iterations 500 \
      --dataset swebench_lite_tasks_local.json \
      --split test \
      --critic pass \
      --disable-condenser
  ) > "$attempt_root/run.log" 2>&1 || rc=$?

  state="$(record_state "$attempt_root" "$instance_id")"
  if (( rc == 0 )) && [[ "$state" == ok ]]; then
    printf 'instance_id=%s\ngpu=%s\nattempt=%s\nfinished_at=%s\noutput=%s\n' \
      "$instance_id" "$GPU_INDEX" "$attempt_seq" "$(date -Is)" "$attempt_root" \
      > "$STATE_ROOT/done/$instance_id"
    rm -f "$CURRENT_CLAIM"
    CURRENT_CLAIM=""
    continue
  fi

  infra_healthy=true
  health_ok || infra_healthy=false
  docker image inspect "$image" >/dev/null 2>&1 || infra_healthy=false
  failure_file="$STATE_ROOT/failure_counts/$instance_id"
  failures=$(cat "$failure_file" 2>/dev/null || printf '0')
  if [[ "$infra_healthy" == true ]]; then
    failures=$((failures + 1))
    printf '%s\n' "$failures" > "$failure_file"
  fi
  if (( failures >= 3 )); then
    printf 'instance_id=%s\ngpu=%s\nattempt=%s\nfailed_at=%s\nrc=%s\nrecord_state=%s\noutput=%s\n' \
      "$instance_id" "$GPU_INDEX" "$attempt_seq" "$(date -Is)" "$rc" "$state" "$attempt_root" \
      > "$STATE_ROOT/failed/$instance_id"
  fi
  rm -f "$CURRENT_CLAIM"
  CURRENT_CLAIM=""
  sleep 10
done

write_status stopped
