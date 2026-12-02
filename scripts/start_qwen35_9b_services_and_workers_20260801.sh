#!/usr/bin/env bash
set -euo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801"
MODEL="/new_disk4/jiayue_pu/data_disk1/models/Qwen/Qwen3.5-9B"
VENV="$ROOT/backups/vllm_envs/qwen36_vllm_rebuild_20260721_env"
REMOTE="jiayue_pu@183.174.228.159"
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p 5102)

# This host exports a global HTTP proxy.  Without an explicit bypass, even
# localhost readiness probes are sent to the proxy and return a misleading
# 502 although vLLM is healthy.
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export no_proxy="$NO_PROXY"

mkdir -p "$QUEUE/logs" "$OUT/logs" "$PROJECT/logs/vllm"
log="$QUEUE/logs/qwen35_9b_transition.log"
exec >>"$log" 2>&1
printf '[%s] transition requested\n' "$(date -Is)"

python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" >/dev/null
if ! grep -qx ready "$QUEUE/gate/qwen36_core_binary_ready"; then
  printf '[%s] core binary gate not ready; refusing model swap\n' "$(date -Is)"
  exit 3
fi

if [[ ! -f "$MODEL/model.safetensors.index.json" ]]; then
  printf 'missing local model: %s\n' "$MODEL" >&2
  exit 4
fi

# File size alone is insufficient: an interrupted mirror download can leave a
# correctly sized sparse/zero-filled shard.  Parse every safetensors header
# before copying the model or retiring a healthy Qwen3.6 service.
"$VENV/bin/python" - "$MODEL" <<'PY'
import json
import pathlib
import sys

from safetensors import safe_open

root = pathlib.Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
invalid = []
for name in shards:
    path = root / name
    try:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        with safe_open(path, framework="pt") as source:
            next(iter(source.keys()), None)
    except Exception as exc:
        invalid.append({"shard": name, "error": repr(exc)})
print({"safetensors_shards": len(shards), "invalid": invalid})
if invalid:
    raise SystemExit(5)
PY

# Stage the locked, already-verified model on node159 before retiring Qwen3.6.
"${SSH[@]}" "$REMOTE" 'mkdir -p /new_disk/jiayue_pu/models/Qwen3.5-9B'
ionice -c3 nice -n 10 rsync -a --partial --checksum --info=progress2 \
  -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 5102' \
  "$MODEL/" "$REMOTE:/new_disk/jiayue_pu/models/Qwen3.5-9B/"
"${SSH[@]}" "$REMOTE" python3 - <<'PY'
import json
import pathlib
import sys

root = pathlib.Path("/new_disk/jiayue_pu/models/Qwen3.5-9B")
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
missing = [
    name
    for name in shards
    if not (root / name).is_file() or (root / name).stat().st_size == 0
]
incomplete = list(root.rglob("*.incomplete"))
print(
    {
        "shards": len(shards),
        "missing": missing,
        "incomplete": [str(path) for path in incomplete],
    }
)
sys.exit(bool(missing or incomplete))
PY

# Install an interpreter wrapper whose argv[0] remains the wrapper path.  vLLM
# invokes sys.executable for architecture inspection and engine subprocesses;
# this ensures every descendant uses the custom glibc on the older node159 OS.
rsync -a -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 5102' \
  "$PROJECT/scripts/remote_python_glibc239_wrapper.sh" \
  "$REMOTE:/new_disk/jiayue_pu/runtime/python3.11-glibc239"
"${SSH[@]}" "$REMOTE" 'chmod 0755 /new_disk/jiayue_pu/runtime/python3.11-glibc239'

# The lane workers have already left Qwen3.6 at this gate.  Swap both members
# of the 4/5 service pair; the 0/1 Qwen3.6 service remains available to MICA.
# Treating the pair atomically avoids a stale 8015 process occupying GPU5
# while a replacement process fails during engine initialization.
pkill -TERM -f 'vllm.entrypoints.openai.api_server.*--port (8014|8015)' || true
sleep 10
pkill -KILL -f 'vllm.entrypoints.openai.api_server.*--port (8014|8015)' || true

for spec in '4 8014' '5 8015'; do
  set -- $spec
  gpu="$1"; port="$2"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --host 127.0.0.1 --port "$port" --api-key token-mica \
    --served-model-name Qwen3.5-9B --tensor-parallel-size 1 \
    --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
    --dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    >"$PROJECT/logs/vllm/qwen35_9b_gpu${gpu}_${port}.log" 2>&1 </dev/null &
done

remote_start='set -e
export NO_PROXY=localhost,127.0.0.1
export no_proxy=$NO_PROXY
mkdir -p /new_disk/jiayue_pu/logs
pkill -TERM -f "^/new_disk/jiayue_pu/runtime/.*vllm.entrypoints.openai.api_server.*--port (8010|8011)" || true
sleep 10
pkill -KILL -f "^/new_disk/jiayue_pu/runtime/.*vllm.entrypoints.openai.api_server.*--port (8010|8011)" || true
PY=/new_disk/jiayue_pu/runtime/python3.11-glibc239
for spec in "0 8010" "1 8011"; do
  set -- $spec; gpu=$1; port=$2
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY \
    -m vllm.entrypoints.openai.api_server \
    --model /new_disk/jiayue_pu/models/Qwen3.5-9B --host 127.0.0.1 --port $port \
    --api-key token-mica --served-model-name Qwen3.5-9B --tensor-parallel-size 1 \
    --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
    --dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    >/new_disk/jiayue_pu/logs/qwen35_9b_gpu${gpu}_${port}.log 2>&1 </dev/null &
done'
"${SSH[@]}" "$REMOTE" "$remote_start"

# Public reachability for Docker workspaces.
if ! ss -ltn | grep -q ':8013 '; then
  nohup python "$ROOT/openhands_swebench_lite/scripts/tcp_forwarder.py" \
    --listen-port 8013 --target-port 8015 \
    >"$QUEUE/logs/qwen35_gpu5_forwarder.log" 2>&1 </dev/null &
fi
if ! ss -ltn | grep -q ':18011 '; then
  nohup ssh -N -L 0.0.0.0:18011:127.0.0.1:8011 \
    -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 -p 5102 "$REMOTE" \
    >"$QUEUE/logs/qwen35_remote_gpu1_tunnel.log" 2>&1 </dev/null &
fi

for port in 8014 8015; do
  for attempt in $(seq 1 60); do
    curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
      "http://127.0.0.1:${port}/v1/models" >/dev/null && break
    sleep 10
  done
  response="$(curl --noproxy '*' -fsS --max-time 5 \
    -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:${port}/v1/models")"
  grep -q 'Qwen3.5-9B' <<<"$response"
done
for port in 8010 8011; do
  for attempt in $(seq 1 60); do
    "${SSH[@]}" "$REMOTE" "curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' http://127.0.0.1:${port}/v1/models >/dev/null" && break
    sleep 10
  done
  "${SSH[@]}" "$REMOTE" \
    "curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' http://127.0.0.1:${port}/v1/models | grep -q 'Qwen3.5-9B'"
done

# Model-specific official evaluators.
for short in lite verified; do
  if [[ "$short" == lite ]]; then dataset='princeton-nlp/SWE-bench_Lite'; else dataset='princeton-nlp/SWE-bench_Verified'; fi
  nohup env SWE_EVAL_DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock" \
    SWE_EVAL_XDG_RUNTIME_DIR="/tmp/xdg-run-1016" \
    python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
      --dataset "$dataset" --split test --timeout 1800 --poll-seconds 60 \
      --generation-root "$OUT/outputs/$short" --eval-root "$OUT/eval/${short}_official" \
      --select "$QUEUE/shards/qwen36_core/${short}.all.txt" \
      --run-id-prefix "qwen35_9b_${short}_binary_repair_20260810" \
      >"$OUT/logs/${short}_official_eval.log" 2>&1 </dev/null &
done
if [[ -f "$QUEUE/gate/verified_lite_gaia_all_models_methods_complete" ]]; then
  nohup python -u "$PROJECT/scripts/incremental_hybridgym_issuelocalize_eval.py" \
    --generation-root "$OUT/outputs/hybridgym_issuelocalize" \
    --eval-root "$OUT/eval/hybridgym_issuelocalize_official" \
    --select "$PROJECT/data/splits/hybridgym_issuelocalize_30repos/all_cases_30repos.txt" \
    --poll-seconds 60 >"$OUT/logs/hybrid_official_eval.log" 2>&1 </dev/null &
fi

for worker in 0 1; do
  nohup bash "$PROJECT/scripts/run_qwen35_9b_baseline_worker_20260801.sh" "$worker" \
    >"$OUT/logs/worker${worker}.launcher.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$OUT/logs/worker${worker}.pid"
done
touch "$QUEUE/gate/qwen35_9b_started"
printf '[%s] Qwen3.5-9B services and two workers started\n' "$(date -Is)"
