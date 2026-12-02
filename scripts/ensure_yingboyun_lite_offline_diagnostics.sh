#!/usr/bin/env bash
set -uo pipefail

REPO=/root/MICA/code_ready
ROOT=/root/data/mica_experiments/yingboyun_lite_offline_diagnostics
VLLM=/root/data/mica_runtime/venvs/vllm-server
TEST_IDS="$REPO/data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt"
DATASET="$REPO/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
PREDICTIONS=/root/data/mica_experiments/yingboyun_lite_official_eval/predictions

mkdir -p "$ROOT/logs"
exec 9>"$ROOT/ensure.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$ROOT/ensure.pid"
trap 'rm -f "$ROOT/ensure.pid"' EXIT

alive() { [[ -n "${1:-}" ]] && kill -0 "$1" 2>/dev/null; }

healthy() {
  local port="$1" model="$2"
  curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/v1/models" 2>/dev/null | \
    python3 -c 'import json,sys; d=json.load(sys.stdin); assert {x["id"] for x in d["data"]}=={sys.argv[1]}' "$model" \
    >/dev/null 2>&1
}

stop_managed() {
  local pid_file="$1" pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if alive "$pid"; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do alive "$pid" || break; sleep 1; done
    alive "$pid" && kill -KILL "$pid" 2>/dev/null || true
  fi
}

start_server() {
  local key="$1" gpu="$2" port="$3" model="$4" tool="$5" reasoning="$6"
  local service="$ROOT/services/$key" pid extra=()
  mkdir -p "$service"
  [[ "$key" == qwen35_4b ]] && extra+=(--language-model-only)
  if ss -ltn "sport = :$port" | tail -n +2 | grep -q .; then
    printf '%s blocked port=%s model=%s\n' "$(date -Is)" "$port" "$key" >> "$ROOT/logs/ensure.log"
    return 1
  fi
  nohup setsid env CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LD_LIBRARY_PATH=/root/data/mica_runtime/conda/mica-py312/lib \
    PATH="$VLLM/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$VLLM/bin/vllm" serve "$model" --enable-auto-tool-choice \
      --tool-call-parser "$tool" --reasoning-parser "$reasoning" "${extra[@]}" \
      --host 127.0.0.1 --port "$port" --api-key token-mica \
      --max-model-len 131072 --served-model-name "$model" \
      --gpu-memory-utilization 0.85 --max-num-seqs 1 --seed 20260727 \
      >> "$service/server.log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$service/server.pid"
  for _ in $(seq 1 360); do
    healthy "$port" "$model" && return 0
    alive "$pid" || return 1
    sleep 5
  done
  return 1
}

start_runner() {
  local key="$1" model="$2" official="$3" port="$4"
  nohup setsid env LITELLM_LOCAL_MODEL_COST_MAP=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$REPO/.venv/bin/python" "$REPO/scripts/run_yingboyun_lite_offline_diagnostics.py" \
      --model-key "$key" --model-path "$model" --official-model "$official" \
      --base-url "http://127.0.0.1:$port/v1" --api-key token-mica \
      --test-ids "$TEST_IDS" --dataset-json "$DATASET" \
      --predictions-root "$PREDICTIONS" --output-root "$ROOT" \
      >> "$ROOT/logs/$key.log" 2>&1 </dev/null &
  printf '%s\n' "$!" > "$ROOT/$key.runner.pid"
}

complete() {
  python3 - "$ROOT/$1/status.json" <<'PY' >/dev/null 2>&1
import json,sys
assert json.load(open(sys.argv[1]))["complete"] is True
PY
}

while true; do
  for spec in \
    'gptoss20b|0|8000|/root/data/gpt-oss-20b|openai|openai_gptoss|gptoss20b-act-baseline-final' \
    'qwen35_4b|1|8001|/root/data/models/Qwen3.5-4B|qwen3_coder|qwen3|qwen35-4b-act-baseline-final'; do
    IFS='|' read -r key gpu port model tool reasoning official <<< "$spec"
    service_pid="$(cat "$ROOT/services/$key/server.pid" 2>/dev/null || true)"
    if healthy "$port" "$model"; then
      printf '0\n' > "$ROOT/services/$key/health_failures"
    else
      failures="$(cat "$ROOT/services/$key/health_failures" 2>/dev/null || echo 0)"
      failures=$((failures + 1))
      printf '%s\n' "$failures" > "$ROOT/services/$key/health_failures"
      if (( failures >= 3 )); then
        stop_managed "$ROOT/services/$key/server.pid"
        start_server "$key" "$gpu" "$port" "$model" "$tool" "$reasoning" || true
        printf '0\n' > "$ROOT/services/$key/health_failures"
      fi
    fi
    runner_pid="$(cat "$ROOT/$key.runner.pid" 2>/dev/null || true)"
    if ! complete "$key" && ! alive "$runner_pid" && healthy "$port" "$model"; then
      start_runner "$key" "$model" "$official" "$port"
    fi
  done
  {
    printf 'updated_at=%s\n' "$(date -Is)"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits
  } > "$ROOT/monitor.status.tmp"
  mv -f "$ROOT/monitor.status.tmp" "$ROOT/monitor.status"
  sleep 60
done
