#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/MICA/code_ready}"
BENCH="${BENCH:-$ROOT/integrations/openhands-benchmarks}"
SELECT_FILE="${SELECT_FILE:-$ROOT/runtime/manifests/swebench_lite.loaded109.txt}"
LOG_ROOT="${LOG_ROOT:-$ROOT/runtime/logs/image_prebuild}"
MAX_WORKERS="${PREBUILD_WORKERS:-1}"
LOG="$LOG_ROOT/swebench_lite_loaded.log"
STATUS="$LOG_ROOT/swebench_lite_loaded.status"
LOCAL_DATASET_NAME="swebench_lite_tasks_local.json"

mkdir -p "$LOG_ROOT"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  DOCKER_HOST="$(tr '\0' '\n' </proc/1/environ | sed -n 's/^DOCKER_HOST=//p' | head -1)"
fi
if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && DOCKER_HOST="unix://$docker_socket"
fi
DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
export DOCKER_HOST DOCKER_API_VERSION
export PATH="/root/data/mica_runtime/bin:$PATH"
export UV_PYTHON="/root/data/mica_runtime/conda/mica-py312/bin/python"
export UV_PYTHON_DOWNLOADS=never
export OPENHANDS_SUPPRESS_BANNER=1
# The server's path to files.pythonhosted.org is high-latency and occasionally
# drops connections. Keep the frozen lockfile, but make its downloads patient
# and serialized so the shared builder can finish once and be cached.
export OPENHANDS_DOCKER_COMMAND_TIMEOUT_SECONDS="${OPENHANDS_DOCKER_COMMAND_TIMEOUT_SECONDS:-900}"
export OPENHANDS_DOCKER_BUILD_NETWORK="${OPENHANDS_DOCKER_BUILD_NETWORK:-host}"
export OPENHANDS_APT_MIRROR="${OPENHANDS_APT_MIRROR:-http://mirrors.aliyun.com/ubuntu}"
export OPENHANDS_BUILDER_UV_HTTP_TIMEOUT="${OPENHANDS_BUILDER_UV_HTTP_TIMEOUT:-600}"
export OPENHANDS_BUILDER_UV_HTTP_RETRIES="${OPENHANDS_BUILDER_UV_HTTP_RETRIES:-20}"
export OPENHANDS_BUILDER_UV_CONCURRENT_DOWNLOADS="${OPENHANDS_BUILDER_UV_CONCURRENT_DOWNLOADS:-1}"
# Avoid a nonessential startup fetch of LiteLLM's online price table.
export LITELLM_LOCAL_MODEL_COST_MAP="true"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"
}

if [[ ! -s "$SELECT_FILE" ]]; then
  log "Missing or empty select file: $SELECT_FILE"
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  log "Docker unavailable at $DOCKER_HOST"
  exit 1
fi
if ! docker buildx inspect --bootstrap >/dev/null 2>&1; then
  log "Docker buildx is unavailable"
  exit 1
fi

selected="$(wc -l < "$SELECT_FILE" | tr -d ' ')"
log "START dataset=SWE-bench_Lite selected=$selected workers=$MAX_WORKERS"

rc=0
(
  cd "$BENCH"
  # Use the repository's frozen 300-task snapshot so formal preparation does
  # not depend on Hugging Face availability.  A basename is intentional:
  # build_images also uses the dataset argument as part of its output path.
  ln -sfn "$ROOT/data/swebench_lite_tasks.json" "$LOCAL_DATASET_NAME"
  "$BENCH/.venv/bin/python" -m benchmarks.swebench.build_images \
    --dataset "$LOCAL_DATASET_NAME" \
    --split test \
    --image ghcr.io/openhands/eval-agent-server \
    --target source-minimal \
    --max-workers "$MAX_WORKERS" \
    --max-retries 1 \
    --select "$SELECT_FILE"
) >> "$LOG" 2>&1 || rc=$?

printf 'finished_at=%s\nselected=%s\nrc=%s\n' \
  "$(date -Is)" "$selected" "$rc" > "$STATUS"
log "DONE selected=$selected rc=$rc"
exit "$rc"
