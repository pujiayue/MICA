#!/usr/bin/env bash
set -euo pipefail

GPU_INDEX="${1:?usage: run_gptoss20b_full300_baseline_shard.sh GPU_INDEX PORT}"
PORT="${2:?usage: run_gptoss20b_full300_baseline_shard.sh GPU_INDEX PORT}"
REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-base-seed20260727}"
BENCH="$REPO_ROOT/integrations/openhands-benchmarks"
SELECT="$EXP_ROOT/preparation/select/gpu${GPU_INDEX}.txt"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID/shards/gpu${GPU_INDEX}"
GENERATION="$RUN_ROOT/generation"
STATUS="$RUN_ROOT/worker.status"

mkdir -p "$GENERATION" "$RUN_ROOT/gate"
printf 'updated_at=%s\nstate=starting\ngpu=%s\nport=%s\n' "$(date -Is)" "$GPU_INDEX" "$PORT" > "$STATUS"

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
export MICA_DOCKER_HOST="$DOCKER_HOST"
export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENHANDS_BUILDKIT_CACHE_MODE=off OPENHANDS_SUPPRESS_BANNER=1
export LITELLM_LOCAL_MODEL_COST_MAP=true IMAGE_TAG_PREFIX=unknown-a91330f
export MICA_LLM_BASE_URL="http://127.0.0.1:${PORT}/v1"
export MICA_LLM_API_KEY=token-mica
export MICA_LLM_MODEL="openai//root/data/gpt-oss-20b"
export MICA_LLM_CUSTOM_TOKENIZER="/root/data/gpt-oss-20b"
export MICA_EXPERIMENT_COMMAND="benchmarks.swebench.run_infer base full300"

LLM_CONFIG="$EXP_ROOT/runtime/config/llm.gpu${GPU_INDEX}.json"
if [[ ! -s "$LLM_CONFIG" || ! -s "$SELECT" ]]; then
  printf 'updated_at=%s\nstate=failed\nreason=missing config or select\n' "$(date -Is)" > "$STATUS"
  exit 2
fi

ln -sfn "$REPO_ROOT/data/swebench_lite_tasks.json" "$BENCH/swebench_lite_tasks_local.json"
printf 'updated_at=%s\nstate=running\ngpu=%s\nport=%s\nselect_count=%s\n' \
  "$(date -Is)" "$GPU_INDEX" "$PORT" "$(wc -l < "$SELECT" | tr -d ' ')" > "$STATUS"

rc=0
(
  cd "$BENCH"
  "$MICA_PYTHON" "$REPO_ROOT/scripts/repro/retry_command.py" \
    --state "$RUN_ROOT/generation.retry-state.json" --attempts 5 --base-cooldown 60 -- \
    "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer \
      "$LLM_CONFIG" \
      --workspace docker \
      --num-workers 1 \
      --n-critic-runs 1 \
      --max-retries 0 \
      --select "$SELECT" \
      --output-dir "$GENERATION" \
      --note "$RUN_ID-gpu${GPU_INDEX}" \
      --max-iterations 500 \
      --dataset swebench_lite_tasks_local.json \
      --split test \
      --critic finish_with_production_patch
) || rc=$?

if (( rc != 0 )); then
  printf 'updated_at=%s\nstate=failed\nrc=%s\n' "$(date -Is)" "$rc" > "$STATUS"
  exit "$rc"
fi

"$MICA_PYTHON" "$REPO_ROOT/scripts/repro/generation_gate.py" \
  --select "$SELECT" \
  --input-glob "$GENERATION/**/output*.jsonl" \
  --ready "$RUN_ROOT/gate/ready_for_eval.jsonl" \
  --retry "$RUN_ROOT/gate/retry.jsonl" \
  --quarantine "$RUN_ROOT/gate/quarantine.jsonl" \
  --summary "$RUN_ROOT/gate/generation_manifest.json"

printf 'updated_at=%s\nstate=complete\nrc=0\n' "$(date -Is)" > "$STATUS"

