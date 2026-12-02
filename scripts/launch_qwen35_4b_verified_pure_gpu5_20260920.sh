#!/usr/bin/env bash
set -euo pipefail

ROOT=/new_disk4/jiayue_pu/MICA
DATA=/new_disk1/jiayue_pu_data
VLLM="$ROOT/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env/bin/vllm"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
RUNNER="$ROOT/code_ready/scripts/run_qwen35_4b_verified_pure_mini50_20260920.py"
MODEL="$DATA/models/Qwen/Qwen3.5-4B"
OUT="$DATA/qwen35_4b_verified_mini50_pure_20260920"
RUNTIME=/var/tmp/jiayue_pu_mica_runtime/qwen35_4b_verified_pure_gpu5_20260920
PORT=8019
mkdir -p "$OUT" "$RUNTIME"
exec 9>"$RUNTIME/launcher.lock"
flock -n 9 || exit 0

# The previous Qwen3.5-9B MI probe must have been retired before reuse.
test -e "$DATA/mica_new_verified_mini_matrix_20260917/qwen35_9b/.complete"
if ps -eo args= | grep -E '[h]ookllm_server.py --mode combined --port 8012' >/dev/null; then
  echo 'GPU5 MI probe server is still running' >&2
  exit 20
fi
used=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
(( used < 4096 )) || { echo "GPU5 still holds ${used} MiB" >&2; exit 21; }
if ss -lptn | grep -E ':8019[[:space:]]' >/dev/null; then
  echo 'Port 8019 is already in use' >&2
  exit 22
fi

(
  cd "$RUNTIME"
  setsid env CUDA_VISIBLE_DEVICES=5 VLLM_WORKER_MULTIPROC_METHOD=spawn \
    HF_HOME="$DATA/cache/huggingface" \
    TRANSFORMERS_CACHE="$DATA/cache/huggingface/transformers" \
    "$VLLM" serve "$MODEL" --host 0.0.0.0 --port "$PORT" \
    --api-key token-mica --served-model-name Qwen3.5-4B --tensor-parallel-size 1 \
    --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.90 \
    --dtype bfloat16 --enable-chunked-prefill --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    >"$RUNTIME/vllm_gpu5_8019.log" 2>&1 </dev/null &
  echo "$!" >"$RUNTIME/vllm_gpu5.pid"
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
[[ "$ready" == true ]] || { echo 'GPU5 Qwen4B model did not become healthy' >&2; exit 23; }
exec "$PY" -u "$RUNNER" --worker 5 >>"$OUT/lane5.log" 2>&1
