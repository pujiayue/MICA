#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-pure-act-rolling-seed20260727}"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
PROXY_ROOT="$RUN_ROOT/services/vllm-sidecar-proxies"
HOST_IP="${MICA_WORKSPACE_LLM_HOST_IP:-$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -1)}"

test -n "$HOST_IP"
command -v socat >/dev/null
mkdir -p "$PROXY_ROOT"
printf '%s\n' "$HOST_IP" > "$PROXY_ROOT/host-ip"

for gpu in 0 1 2 3; do
  source_port=$((8010 + gpu))
  proxy_port=$((8110 + gpu))
  pid_file="$PROXY_ROOT/gpu$gpu.pid"
  log_file="$PROXY_ROOT/gpu$gpu.log"
  if [[ -s "$pid_file" ]]; then
    old_pid=$(cat "$pid_file")
    if kill -0 "$old_pid" 2>/dev/null && \
      ps -p "$old_pid" -o args= | grep -Fq "TCP4-LISTEN:$proxy_port"; then
      continue
    fi
  fi
  nohup setsid socat \
    "TCP4-LISTEN:$proxy_port,bind=$HOST_IP,reuseaddr,fork" \
    "TCP4:127.0.0.1:$source_port" \
    >"$log_file" 2>&1 </dev/null &
  printf '%s\n' "$!" > "$pid_file"
done

for gpu in 0 1 2 3; do
  proxy_port=$((8110 + gpu))
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 "http://$HOST_IP:$proxy_port/health" >/dev/null; then
      break
    fi
    sleep 1
  done
  curl -fsS --max-time 2 "http://$HOST_IP:$proxy_port/health" >/dev/null
done

echo "$HOST_IP"
