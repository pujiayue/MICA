#!/usr/bin/env bash
set -euo pipefail

ROOT="${MICA_SERVICE_ROOT:-/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921}"
GPUS="${MICA_ACT_PHYSICAL_GPUS:-0,1}"
PORT="${MICA_ACT_PORT:-8000}"
MODEL=/root/data1/models/Qwen3.6-35B-A3B
VLLM=/root/data/mica_runtime/venvs/vllm-server/bin/vllm
STATUS="$ROOT/runtime/service.status"
mkdir -p "$ROOT/runtime"
exec 9>"$ROOT/runtime/service.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$ROOT/runtime/service.pid"
child=""

write_status() {
  local phase="$1" note="$2" temporary="$STATUS.$$"
  printf 'updated_at=%s\nstate=running\nphase=%s\nnote=%s\n' \
    "$(date -Is)" "$phase" "$note" >"$temporary"
  mv "$temporary" "$STATUS"
}

cleanup() {
  if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
    kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true
    for _ in {1..30}; do kill -0 "$child" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$child" 2>/dev/null || true
  fi
  rm -f "$ROOT/runtime/service.pid"
}
trap cleanup EXIT INT TERM

write_status starting_qwen36_act "loading BF16 checkpoint across GPU$GPUS with TP=2 and max_num_seqs=2"
setsid env CUDA_VISIBLE_DEVICES="$GPUS" NCCL_IB_DISABLE=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --api-key token-mica \
    --served-model-name "$MODEL" --tensor-parallel-size 2 \
    --max-model-len 32768 --max-num-seqs 2 --gpu-memory-utilization 0.90 \
    --dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --language-model-only \
    --disable-custom-all-reduce \
    >>"$ROOT/runtime/act.log" 2>&1 &
child=$!

for _ in {1..240}; do
  if curl --noproxy '*' -fsS --max-time 4 \
      -H 'Authorization: Bearer token-mica' \
      "http://127.0.0.1:$PORT/v1/models" \
      | grep -Fq "\"id\":\"$MODEL\""; then
    write_status qwen36_act_ready "same-model TP=2 Act endpoint healthy; two L1 arms may share two request slots"
    while kill -0 "$child" 2>/dev/null; do sleep 15; done
    wait "$child"
    exit $?
  fi
  kill -0 "$child" 2>/dev/null || {
    write_status blocked "Qwen36 Act service exited during startup; inspect runtime/act.log"
    wait "$child" || true
    exit 4
  }
  sleep 5
done
write_status blocked "Qwen36 Act service startup timed out"
exit 5
