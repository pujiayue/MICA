#!/bin/bash
# start_hook_servers.sh — Start real MI probe servers on GPU 0 (attn) and GPU 2 (hs)
#
# Usage:
#   bash scripts/start_hook_servers.sh            # start both
#   bash scripts/start_hook_servers.sh attn       # attention only (GPU 0, port 8011)
#   bash scripts/start_hook_servers.sh hs         # hidden states only (GPU 2, port 8012)
#   bash scripts/start_hook_servers.sh stop       # kill all running servers

set -euo pipefail

PYTHON="${MICA_HOOK_PYTHON:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
SERVER_SCRIPT="$SCRIPT_DIR/hookllm_server.py"
PID_FILE_ATTN="$PROJECT_ROOT/logs/hook_attn.pid"
PID_FILE_HS="$PROJECT_ROOT/logs/hook_hs.pid"

# GPU and port assignment
ATTN_GPU="${MICA_ATTN_GPU:-0}"
ATTN_PORT=8011
HS_GPU="${MICA_HS_GPU:-2}"
HS_PORT=8012

GPU_MEM_UTIL=0.90
MAX_MODEL_LEN=2048

mkdir -p "$LOG_DIR"

# ── helpers ─────────────────────────────────────────────────────────────────

start_attn() {
    echo "[start_hook_servers] Starting ATTENTION server (GPU $ATTN_GPU, port $ATTN_PORT)..."
    CUDA_VISIBLE_DEVICES=$ATTN_GPU \
      PYTHONNOUSERSITE=1 \
      VLLM_USE_V1=1 \
      VLLM_WORKER_MULTIPROC_METHOD=spawn \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      setsid nohup "$PYTHON" "$SERVER_SCRIPT" \
        --mode attention \
        --port "$ATTN_PORT" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-model-len "$MAX_MODEL_LEN" \
      > "$LOG_DIR/hook_attn.log" 2>&1 &
    echo $! > "$PID_FILE_ATTN"
    echo "[start_hook_servers]   PID=$(cat $PID_FILE_ATTN)  log=$LOG_DIR/hook_attn.log"
}

start_hs() {
    echo "[start_hook_servers] Starting HIDDEN STATES server (GPU $HS_GPU, port $HS_PORT)..."
    CUDA_VISIBLE_DEVICES=$HS_GPU \
      PYTHONNOUSERSITE=1 \
      VLLM_USE_V1=1 \
      VLLM_WORKER_MULTIPROC_METHOD=spawn \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      setsid nohup "$PYTHON" "$SERVER_SCRIPT" \
        --mode hidden_states \
        --port "$HS_PORT" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-model-len "$MAX_MODEL_LEN" \
      > "$LOG_DIR/hook_hs.log" 2>&1 &
    echo $! > "$PID_FILE_HS"
    echo "[start_hook_servers]   PID=$(cat $PID_FILE_HS)  log=$LOG_DIR/hook_hs.log"
}

stop_all() {
    for pf in "$PID_FILE_ATTN" "$PID_FILE_HS"; do
        if [ -f "$pf" ]; then
            pid=$(cat "$pf")
            if kill -0 "$pid" 2>/dev/null; then
                echo "[start_hook_servers] Killing PID $pid"
                kill "$pid" 2>/dev/null || true
                # Also kill any child processes (vLLM workers)
                pkill -P "$pid" 2>/dev/null || true
            fi
            rm -f "$pf"
        fi
    done
    echo "[start_hook_servers] All hook servers stopped."
}

wait_and_healthcheck() {
    local port=$1
    local name=$2
    local started=$SECONDS
    echo "[start_hook_servers] Waiting for $name (port $port) to load model..."
    while [ $((SECONDS - started)) -lt 900 ]; do
        if curl --noproxy '*' -sf --max-time 5 "http://localhost:${port}/health" \
          | grep -q '"evidence": "direct_model_internal"'; then
            result=$(curl --noproxy '*' -s "http://localhost:${port}/health")
            echo "[start_hook_servers]   $name OK: $result"
            return 0
        fi
        sleep 5
        printf "."
    done
    echo ""
    echo "[start_hook_servers] ERROR: $name did not return direct Hook identity within 900s"
    return 1
}

real_probecheck() {
    local port=$1 expected=$2 payload=$3 result
    result=$(curl --noproxy '*' -sSf --max-time 180 -H 'Content-Type: application/json' \
      --data "$payload" "http://localhost:${port}/probe")
    printf '%s' "$result" | "$PYTHON" -c '
import json, math, sys
d=json.load(sys.stdin); expected=sys.argv[1]
assert d.get("_source") == expected, d
vals=(list((d.get("layer_norms") or {}).values()) if "hidden" in expected else
      [d.get("attention_to_goal"), d.get("attention_to_last_tool")])
assert vals and all(isinstance(v,(int,float)) and math.isfinite(v) for v in vals), d
print(json.dumps(d))
' "$expected"
}

# ── dispatch ─────────────────────────────────────────────────────────────────

MODE="${1:-both}"

case "$MODE" in
    stop)
        stop_all
        ;;
    attn)
        start_attn
        wait_and_healthcheck "$ATTN_PORT" "attn_server"
        ;;
    hs)
        start_hs
        wait_and_healthcheck "$HS_PORT" "hs_server"
        ;;
    both|*)
        start_attn
        sleep 3          # stagger startup so GPU memory allocations don't race
        start_hs
        echo ""
        wait_and_healthcheck "$ATTN_PORT" "attn_server" & attn_wait_pid=$!
        wait_and_healthcheck "$HS_PORT"   "hs_server"   & hs_wait_pid=$!
        wait "$attn_wait_pid"
        wait "$hs_wait_pid"
        real_probecheck "$ATTN_PORT" direct_attention_hook \
          '{"prompt":"Task: fix code. Tool: tests failed.","goal_text":"fix code","last_tool_text":"tests failed"}'
        real_probecheck "$HS_PORT" direct_hidden_state_hook \
          '{"prompt":"Task: fix code. Tool: tests failed.","layers":[8,16,24]}'
        echo ""
        echo "[start_hook_servers] Both servers ready."
        echo "  Attention:    POST http://localhost:$ATTN_PORT/probe"
        echo "  HiddenStates: POST http://localhost:$HS_PORT/probe"
        echo "  Config:       set probes.attn_hook_server_url / hs_hook_server_url in config.yaml"
        ;;
esac
