#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-base-seed20260727}"
SERVE_ENV="${SERVE_ENV:-/root/data/mica_runtime/venvs/gptoss-serve}"
MODEL_ALIAS="${MODEL_ALIAS:-/root/data/gpt-oss-20b}"
PORT_BASE="${PORT_BASE:-8010}"
START_TIMEOUT="${MODEL_START_TIMEOUT:-1800}"
PREFIX="unknown-a91330f"
SERVICE_ROOT="$EXP_ROOT/services"
LAUNCH_LOG="$EXP_ROOT/baseline/$RUN_ID/launch.log"
LAUNCH_STATUS="$EXP_ROOT/baseline/$RUN_ID/launch.status"
ROLLING_ROOT="/root/data/mica_experiments/swebench_lite_prebuild"

mkdir -p "$SERVICE_ROOT" "$(dirname "$LAUNCH_LOG")"
exec > >(tee -a "$LAUNCH_LOG") 2>&1

write_status() {
  local state="$1" note="${2:-}"
  printf 'updated_at=%s\nstate=%s\nnote=%s\n' "$(date -Is)" "$state" "$note" > "$LAUNCH_STATUS"
}

fail() {
  write_status failed "$*"
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

write_status checking "formal launch gates"
[[ -x "$SERVE_ENV/bin/transformers" ]] || fail "GPT-OSS serving environment is incomplete"
install_pid="$(cat "$EXP_ROOT/preparation/serve-env-install.pid" 2>/dev/null || true)"
if [[ -n "$install_pid" ]] && kill -0 "$install_pid" 2>/dev/null; then
  fail "GPT-OSS serving environment installation is still running (pid=$install_pid)"
fi
if ! "$SERVE_ENV/bin/python" - <<'PY'
from importlib.metadata import version

def parsed(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version(name).split("+")[0].split(".")[:3])

required = {"torch": (2, 8), "triton": (3, 4), "transformers": (5, 0), "kernels": (0, 12)}
found = {name: version(name) for name in required}
for name, minimum in required.items():
    if parsed(name) < minimum:
        raise SystemExit(f"{name}={found[name]} is below {'.'.join(map(str, minimum))}")
print("GPT-OSS serving versions:", found)
PY
then
  fail "GPT-OSS serving package version gate failed"
fi

rolling_pid="$(cat "$ROLLING_ROOT/rolling_supervisor.pid" 2>/dev/null || true)"
if [[ -n "$rolling_pid" ]] && kill -0 "$rolling_pid" 2>/dev/null; then
  fail "official/agent image prebuild is still running (pid=$rolling_pid)"
fi
rolling_state="$(sed -n 's/^state=//p' "$ROLLING_ROOT/rolling_supervisor.status" 2>/dev/null | tail -1)"
[[ "$rolling_state" == complete ]] || fail "prebuild state is ${rolling_state:-missing}, expected complete"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable; GPUs have not been attached"
mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits)
((${#gpu_rows[@]} > 0)) || fail "no GPUs detected"
gpu_ids=()
for row in "${gpu_rows[@]}"; do
  gpu="${row%%,*}"
  memory="${row##*,}"
  gpu="${gpu//[[:space:]]/}"
  memory="${memory//[[:space:]]/}"
  (( memory >= 15360 )) || fail "GPU${gpu} has only ${memory} MiB; at least 15360 MiB is required"
  gpu_ids+=("$gpu")
done
gpu_csv="$(IFS=,; printf '%s' "${gpu_ids[*]}")"
printf 'Detected GPUs: %s\n' "$gpu_csv"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && export DOCKER_HOST="unix://$docker_socket"
fi
[[ -n "${DOCKER_HOST:-}" ]] || fail "platform DinD socket was not found"
export DOCKER_API_VERSION=1.45 MICA_DOCKER_HOST="$DOCKER_HOST"

"/usr/bin/python3" "$REPO_ROOT/scripts/gptoss20b_full300_prepare.py" \
  --experiment-root "$EXP_ROOT" --gpu-indices "$gpu_csv" \
  --image-tag-prefix "$PREFIX" --verify-docker || fail "full-300 data/model/Docker verification failed"

mapfile -t lock_images < <(
  docker image ls --format '{{.Repository}}:{{.Tag}}' |
    awk '/^swebench\/sweb\.eval\.x86_64\./ || \
         /^ghcr\.io\/openhands\/eval-agent-server:unknown-a91330f-.*-source-minimal$/ || \
         /^python:3\.12-bullseye$/ || /^ghcr\.io\/astral-sh\/uv:latest$/ || \
         /^docker\/dockerfile:1\.7$/ {print}' | sort -u
)
((${#lock_images[@]} >= 603)) || fail "Docker lock candidate count ${#lock_images[@]} is below 603"
export MICA_RUNTIME_ROOT="$EXP_ROOT/runtime"
export MICA_DATA_ROOT="$EXP_ROOT/runtime/data"
export MICA_MODEL_ROOT="$EXP_ROOT/runtime/models"
export MICA_OUTPUT_ROOT="$EXP_ROOT/runtime/outputs"
export MICA_CACHE_ROOT="$EXP_ROOT/runtime/cache"
export MICA_LOG_ROOT="$EXP_ROOT/runtime/logs"
export MICA_PYTHON="$REPO_ROOT/.venv/bin/python"
export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENHANDS_BUILDKIT_CACHE_MODE=off OPENHANDS_SUPPRESS_BANNER=1
export LITELLM_LOCAL_MODEL_COST_MAP=true IMAGE_TAG_PREFIX="$PREFIX"
export MICA_LLM_API_KEY=token-mica
export MICA_LLM_MODEL="openai/$MODEL_ALIAS"
export MICA_LLM_CUSTOM_TOKENIZER="$MODEL_ALIAS"
source "$REPO_ROOT/scripts/repro/runtime_env.sh"

"$MICA_PYTHON" "$REPO_ROOT/scripts/repro/docker_lock.py" --write "${lock_images[@]}" \
  || fail "Docker image lock creation failed"

started_pids=()
cleanup_new_servers() {
  local pid
  for pid in "${started_pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
}
trap cleanup_new_servers ERR INT TERM

for gpu in "${gpu_ids[@]}"; do
  port=$((PORT_BASE + gpu))
  service_dir="$SERVICE_ROOT/gpu${gpu}"
  mkdir -p "$service_dir"
  pid_file="$service_dir/server.pid"
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    printf 'Reusing managed model server pid=%s gpu=%s port=%s\n' "$pid" "$gpu" "$port"
    continue
  fi
  if ss -ltn "sport = :$port" 2>/dev/null | tail -n +2 | grep -q .; then
    fail "port $port is occupied by an unmanaged process"
  fi
  nohup env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    HF_HOME="$EXP_ROOT/runtime/cache/huggingface" \
    HUGGINGFACE_HUB_CACHE="$EXP_ROOT/runtime/cache/huggingface/hub" \
    TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    "$SERVE_ENV/bin/transformers" serve "$MODEL_ALIAS" \
      --host 127.0.0.1 --port "$port" --device cuda:0 --dtype auto \
      --reasoning auto --chat-template-kwargs '{"reasoning_effort":"high"}' \
      --default-seed 20260727 --log-level info \
      >"$service_dir/server.log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$pid_file"
  started_pids+=("$pid")
  printf 'Started model server pid=%s gpu=%s port=%s\n' "$pid" "$gpu" "$port"
done

deadline=$((SECONDS + START_TIMEOUT))
for gpu in "${gpu_ids[@]}"; do
  port=$((PORT_BASE + gpu))
  pid="$(cat "$SERVICE_ROOT/gpu${gpu}/server.pid")"
  while true; do
    kill -0 "$pid" 2>/dev/null || fail "model server exited on GPU${gpu}; inspect $SERVICE_ROOT/gpu${gpu}/server.log"
    if curl --noproxy '*' --silent --fail --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      break
    fi
    (( SECONDS < deadline )) || fail "timed out waiting for model server on GPU${gpu}"
    sleep 10
  done
  "/usr/bin/python3" "$REPO_ROOT/scripts/smoke_openai_tool_server.py" \
    --base-url "http://127.0.0.1:${port}/v1" --model "$MODEL_ALIAS" \
    || fail "native tool-call smoke failed on GPU${gpu}"
  printf 'Model and native tool calling verified on GPU%s\n' "$gpu"
done

export MICA_LLM_BASE_URL="http://127.0.0.1:$((PORT_BASE + gpu_ids[0]))/v1"
"$MICA_PYTHON" "$REPO_ROOT/scripts/repro/preflight.py" \
  --profile generation --dataset swe_lite --model-url "$MICA_LLM_BASE_URL" \
  || fail "canonical generation preflight failed"

for gpu in "${gpu_ids[@]}"; do
  port=$((PORT_BASE + gpu))
  select="$EXP_ROOT/preparation/select/gpu${gpu}.txt"
  output="$EXP_ROOT/baseline/$RUN_ID/shards/gpu${gpu}/generation"
  config="$EXP_ROOT/runtime/config/llm.gpu${gpu}.json"
  export MICA_LLM_BASE_URL="http://127.0.0.1:${port}/v1"
  "$MICA_PYTHON" "$REPO_ROOT/scripts/repro/render_llm_config.py" --output "$config"
  "$MICA_PYTHON" "$REPO_ROOT/scripts/repro/experiment_preflight.py" \
    --select "$select" --output-root "$output" --method base \
    --model-url "$MICA_LLM_BASE_URL" --api-key token-mica --gpus "$gpu" \
    || fail "per-shard experiment preflight failed on GPU${gpu}"
done

for gpu in "${gpu_ids[@]}"; do
  port=$((PORT_BASE + gpu))
  shard_root="$EXP_ROOT/baseline/$RUN_ID/shards/gpu${gpu}"
  mkdir -p "$shard_root"
  nohup env REPO_ROOT="$REPO_ROOT" EXP_ROOT="$EXP_ROOT" RUN_ID="$RUN_ID" \
    "$REPO_ROOT/scripts/run_gptoss20b_full300_baseline_shard.sh" "$gpu" "$port" \
    >"$shard_root/worker.log" 2>&1 </dev/null &
  printf '%s\n' "$!" > "$shard_root/worker.pid"
  printf 'Started baseline shard gpu=%s pid=%s tasks=%s\n' \
    "$gpu" "$!" "$(wc -l < "$EXP_ROOT/preparation/select/gpu${gpu}.txt" | tr -d ' ')"
done

trap - ERR INT TERM
printf 'launched_at=%s\ngpus=%s\nrun_id=%s\n' "$(date -Is)" "$gpu_csv" "$RUN_ID" \
  > "$EXP_ROOT/baseline/$RUN_ID/launched.marker"
write_status running "all GPU shards launched"
printf 'Baseline launch complete: %s\n' "$EXP_ROOT/baseline/$RUN_ID"
