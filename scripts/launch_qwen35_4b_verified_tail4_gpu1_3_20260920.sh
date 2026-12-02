#!/usr/bin/env bash
set -euo pipefail

# Close the four non-binary Qwen3.5-4B SWE-Verified baseline cases without
# touching the still-running Qwen3.5-9B L1 workers on GPU0/4/7.
ROOT=/new_disk4/jiayue_pu/MICA
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PROJECT="$ROOT/mica_project"
PY="$BENCH/.venv/bin/python"
VLLM="$ROOT/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/vllm"
MODEL=/new_disk1/jiayue_pu_data/models/Qwen/Qwen3.5-4B
OUT=/new_disk1/jiayue_pu_data/qwen35_4b_swe_verified_tail4_20260920
RUNTIME=/var/tmp/jiayue_pu_mica_runtime/qwen35_4b_verified_tail4_20260920
mkdir -p "$OUT/select" "$OUT/generation" "$OUT/eval" "$OUT/logs" "$RUNTIME"
exec 9>"$RUNTIME/launcher.lock"
flock -n 9 || exit 0

printf '%s\n' astropy__astropy-14598 scikit-learn__scikit-learn-14710 >"$OUT/select/gpu1.txt"
printf '%s\n' django__django-15525 >"$OUT/select/gpu2.txt"
printf '%s\n' matplotlib__matplotlib-20488 >"$OUT/select/gpu3.txt"
printf '%s\n' astropy__astropy-14598 scikit-learn__scikit-learn-14710 \
  django__django-15525 matplotlib__matplotlib-20488 >"$OUT/select/all.txt"

health() {
  local port="$1"
  curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; assert json.load(sys.stdin)["data"][0]["id"] == "Qwen3.5-4B"' 2>/dev/null
}

# Only retire the three idle 9B API processes. They share a process group with
# GPU0/4, so signaling the group would destroy active cases.
for gpu in 1 2 3; do
  port=$((8022 + gpu))
  if health "$port"; then continue; fi
  running=$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/metrics" 2>/dev/null |
    awk '/^vllm:num_requests_(running|waiting)\{/ {sum += $NF} END {print sum+0}')
  [[ "$running" == 0 ]] || { echo "port $port has active requests" >&2; exit 20; }
  pid=$(ss -lptn | sed -n "/127.0.0.1:$port /s/.*pid=\([0-9][0-9]*\).*/\1/p" | head -1)
  [[ "$pid" =~ ^[0-9]+$ ]] || { echo "cannot identify port $port owner" >&2; exit 21; }
  cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline")
  [[ "$cmd" == *'vllm.entrypoints.openai.api_server'* &&
     "$cmd" == *'Qwen3.5-9B'* && "$cmd" == *"--port $port"* ]] || {
    echo "refusing to stop unexpected port $port process $pid" >&2; exit 22;
  }
  kill -TERM "$pid"
done

for gpu in 1 2 3; do
  port=$((8022 + gpu))
  for _ in $(seq 1 120); do
    if ! ss -lptn | grep -Fq "127.0.0.1:$port "; then break; fi
    sleep 2
  done
  if ss -lptn | grep -Fq "127.0.0.1:$port "; then
    echo "old service still owns port $port" >&2; exit 23
  fi
  for _ in $(seq 1 120); do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    (( used < 4096 )) && break
    sleep 2
  done
  (( used < 4096 )) || { echo "GPU$gpu still holds ${used} MiB" >&2; exit 25; }
  (
    cd "$RUNTIME"
    setsid env CUDA_VISIBLE_DEVICES="$gpu" VLLM_WORKER_MULTIPROC_METHOD=spawn \
      HF_HOME=/new_disk1/jiayue_pu_data/cache/huggingface \
      TRANSFORMERS_CACHE=/new_disk1/jiayue_pu_data/cache/huggingface/transformers \
      "$VLLM" serve "$MODEL" --host 0.0.0.0 --port "$port" \
      --api-key token-mica --served-model-name Qwen3.5-4B --tensor-parallel-size 1 \
      --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.90 \
      --dtype bfloat16 --enable-chunked-prefill --enable-prefix-caching \
      --enable-auto-tool-choice --tool-call-parser qwen3_xml \
      >"$RUNTIME/vllm_gpu${gpu}_${port}.log" 2>&1 </dev/null &
    echo "$!" >"$RUNTIME/vllm_gpu${gpu}.pid"
  )
  ready=false
  for _ in $(seq 1 180); do
    if health "$port"; then ready=true; break; fi
    sleep 5
  done
  [[ "$ready" == true ]] || { echo "4B service not healthy on $port" >&2; exit 24; }
done

source "$PROJECT/scripts/mica_runtime_env_20260814.sh"
export MICA_DOCKER_PROFILE=emergency
export DOCKER_HOST=unix:///tmp/xdg-run-1016-mica-sda/docker.sock
export XDG_RUNTIME_DIR=/tmp/xdg-run-1016-mica-sda
export LITELLM_LOCAL_MODEL_COST_MAP=True MICA_OFFLINE_BUILD=1 OPENHANDS_SUPPRESS_BANNER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CONVERSATION_TIMEOUT=21600
export NO_PROXY=localhost,127.0.0.1,183.174.228.138 no_proxy=localhost,127.0.0.1,183.174.228.138
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
timeout 20 docker info >/dev/null

for gpu in 1 2 3; do
  port=$((8022 + gpu))
  (
    cd "$BENCH"
    "$PY" -m benchmarks.swebench.run_infer ".llm_config/qwen35_4b_local_gpu${gpu}_${port}.json" \
      --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 1 \
      --select "$OUT/select/gpu${gpu}.txt" --output-dir "$OUT/generation" \
      --note "qwen35_4b_verified_tail4_gpu${gpu}_20260920" \
      --dataset princeton-nlp/SWE-bench_Verified --split test \
      --max-iterations 500 --critic finish_with_production_patch
  ) >"$OUT/logs/generation_gpu${gpu}.log" 2>&1 &
  echo "$!" >"$RUNTIME/generation_gpu${gpu}.pid"
done
wait || true

# One bounded official evaluation pass; retain non-binary failures for audit.
"$PY" -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
  --dataset princeton-nlp/SWE-bench_Verified --split test --timeout 1800 \
  --poll-seconds 30 --generation-root "$OUT/generation" --eval-root "$OUT/eval" \
  --select "$OUT/select/all.txt" --run-id-prefix qwen35_4b_verified_tail4_20260920 \
  --once >"$OUT/logs/official_eval_once.log" 2>&1
