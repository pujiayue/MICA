#!/usr/bin/env bash
set -euo pipefail

ROOT=/new_disk4/jiayue_pu/MICA
DATA=/new_disk1/jiayue_pu_data
VLLM="$ROOT/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/vllm"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
RUNNER="$ROOT/code_ready/scripts/run_qwen35_4b_verified_pure_mini50_20260920.py"
MODEL="$DATA/models/Qwen/Qwen3.5-4B"
OUT="$DATA/qwen35_4b_verified_mini50_pure_20260920"
RUNTIME=/var/tmp/jiayue_pu_mica_runtime/qwen35_4b_verified_pure_gpu4_20260920
PORT=8018
mkdir -p "$OUT" "$RUNTIME"
exec 9>"$RUNTIME/launcher.lock"
flock -n 9 || exit 0

if ps -eo args= | grep -E '[r]un_ca_rewind_loop.py.*qwen35_l1_8018.yaml' >/dev/null; then
  echo 'GPU4 still has a Qwen9B L1 recovery case' >&2
  exit 20
fi
running=$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$PORT/metrics" 2>/dev/null |
  awk '/^vllm:num_requests_(running|waiting)\{/ {sum += $NF} END {print sum+0}')
[[ "$running" == 0 ]] || { echo "GPU4 has $running active requests" >&2; exit 21; }
pid=$(ss -lptn | sed -n "/127.0.0.1:$PORT /s/.*pid=\([0-9][0-9]*\).*/\1/p" | head -1)
[[ "$pid" =~ ^[0-9]+$ ]] || { echo 'cannot identify GPU4 model owner' >&2; exit 22; }
cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline")
[[ "$cmd" == *'vllm.entrypoints.openai.api_server'* &&
   "$cmd" == *'Qwen3.5-9B'* && "$cmd" == *'--port 8018'* ]] || {
  echo "refusing to stop unexpected GPU4 process $pid" >&2; exit 23;
}
kill -TERM "$pid"
for _ in $(seq 1 120); do
  used=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  (( used < 4096 )) && break
  sleep 2
done
(( used < 4096 )) || { echo "GPU4 still holds ${used} MiB" >&2; exit 24; }

(
  cd "$RUNTIME"
  setsid env CUDA_VISIBLE_DEVICES=4 VLLM_WORKER_MULTIPROC_METHOD=spawn \
    HF_HOME="$DATA/cache/huggingface" \
    TRANSFORMERS_CACHE="$DATA/cache/huggingface/transformers" \
    "$VLLM" serve "$MODEL" --host 0.0.0.0 --port "$PORT" \
    --api-key token-mica --served-model-name Qwen3.5-4B --tensor-parallel-size 1 \
    --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.90 \
    --dtype bfloat16 --enable-chunked-prefill --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    >"$RUNTIME/vllm_gpu4_8018.log" 2>&1 </dev/null &
  echo "$!" >"$RUNTIME/vllm_gpu4.pid"
)
ready=false
for _ in $(seq 1 180); do
  if curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
       "http://127.0.0.1:$PORT/v1/models" 2>/dev/null |
       python3 -c 'import sys,json; assert json.load(sys.stdin)["data"][0]["id"] == "Qwen3.5-4B"' 2>/dev/null; then
    ready=true
    break
  fi
  sleep 5
done
[[ "$ready" == true ]] || { echo 'GPU4 Qwen4B model did not become healthy' >&2; exit 25; }

while [[ ! -e "$OUT/.complete" && ! -e "$OUT/PAUSE" ]]; do
  "$PY" -u "$RUNNER" --worker 1 >>"$OUT/lane1_gpu4.log" 2>&1 || true
  sleep 30
done
