#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/qwen35_9b_swe_lite_full300/current}"
RUN_ID="${RUN_ID:-qwen35-9b-swe-lite-baseline-completion-20260912}"
EXPECTED_INSTANCES="${EXPECTED_INSTANCES:-7}"
MODEL_ALIAS="${MODEL_ALIAS:-/root/data/models/Qwen3.5-9B}"
MODEL_LABEL="Qwen3.5-9B"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-9B}"
MODEL_VENV="${MODEL_VENV:-/root/data/mica_runtime/venvs/vllm-server}"
SOURCE_SELECT="${SOURCE_SELECT:-/root/data/mica_experiments/qwen35_9b_swe_lite_full300/preparation/select/baseline_rerun7.txt}"
WORKER="$REPO_ROOT/scripts/run_qwen35_9b_durable_baseline_worker.sh"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
MASTER_SELECT="${MASTER_SELECT:-$SOURCE_SELECT}"
PROXY_ROOT="$RUN_ROOT/services/vllm-sidecar-proxies"
OCI_RECORD_ROOT="/root/data/swebench_lite_official_images/.agent_prebuild_oci/records"
GPU_IDS=(0 1)
PARALLEL_MARKER="$RUN_ROOT/state/ENABLE_DUAL_BUILDKIT"
RESERVE_GPU0_MARKER="$RUN_ROOT/state/RESERVE_GPU0_FOR_AGENTTRACER"
if [[ -e "$RESERVE_GPU0_MARKER" ]]; then
  WORKER_GPU_IDS=(1)
  EXPECTED_RUNTIME_WORKERS_LAUNCH=1
  SERIALIZE_BUILDKIT_RUNTIME_LAUNCH=1
  WORKER_MODE=gpu1_only_gpu0_reserved_for_agenttracer
  WORKER_GPU_CSV=1
elif [[ -e "$PARALLEL_MARKER" ]]; then
  WORKER_GPU_IDS=(0 1)
  EXPECTED_RUNTIME_WORKERS_LAUNCH=2
  SERIALIZE_BUILDKIT_RUNTIME_LAUNCH=0
  WORKER_MODE=dual_buildkit_canary
  WORKER_GPU_CSV=0,1
else
  WORKER_GPU_IDS=(0)
  EXPECTED_RUNTIME_WORKERS_LAUNCH=1
  SERIALIZE_BUILDKIT_RUNTIME_LAUNCH=1
  WORKER_MODE=single_buildkit_stable
  WORKER_GPU_CSV=0
fi

mkdir -p "$RUN_ROOT/config" "$RUN_ROOT/services" "$RUN_ROOT/workers" \
  "$RUN_ROOT/state" "$PROXY_ROOT" "$(dirname "$MASTER_SELECT")"
test -x "$WORKER"
[[ "$EXPECTED_INSTANCES" =~ ^[1-9][0-9]*$ ]]
if [[ ! -s "$MASTER_SELECT" ]]; then
  if (( EXPECTED_INSTANCES == 300 )); then
    cp "$SOURCE_SELECT" "$MASTER_SELECT"
  else
    echo "subset MASTER_SELECT is missing: $MASTER_SELECT" >&2
    exit 1
  fi
fi
test -s "$MASTER_SELECT"
test "$(grep -cve '^[[:space:]]*$' "$MASTER_SELECT")" -eq "$EXPECTED_INSTANCES"

python3 - "$MODEL_ALIAS" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text(encoding="utf-8"))
assert config["model_type"] == "qwen3_5"
assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
assert config["text_config"]["num_hidden_layers"] == 32
assert config["text_config"]["hidden_size"] == 4096
index = json.loads(
    (root / "model.safetensors.index.json").read_text(encoding="utf-8")
)
shards = sorted(set(index["weight_map"].values()))
assert shards == [f"model.safetensors-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
assert index["metadata"]["total_size"] == 19306216416
assert all((root / name).is_file() and (root / name).stat().st_size > 0 for name in shards)
PY

for gpu in "${GPU_IDS[@]}"; do
  port="$((8010 + gpu))"
  mkdir -p "$RUN_ROOT/services/gpu$gpu"
  pid="$(cat "$RUN_ROOT/services/gpu$gpu/server.pid" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    # A first model load includes torch.compile/profiling and can take several
    # minutes. Treat an alive managed PID as "starting" and wait; launching a
    # duplicate replica on the same GPU would only create OOM/port races.
    for _ in $(seq 1 180); do
      if curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
         "http://127.0.0.1:$port/health" >/dev/null 2>&1 && \
         curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
         "http://127.0.0.1:$port/v1/models" | grep -Fq "$SERVED_MODEL_NAME"; then
        break
      fi
      kill -0 "$pid" 2>/dev/null || break
      sleep 5
    done
    if kill -0 "$pid" 2>/dev/null && \
       curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
         "http://127.0.0.1:$port/health" >/dev/null 2>&1 && \
       curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
         "http://127.0.0.1:$port/v1/models" | grep -Fq "$SERVED_MODEL_NAME"; then
      continue
    fi
    if kill -0 "$pid" 2>/dev/null; then
      echo "managed model pid $pid did not become healthy on port $port" >&2
      exit 1
    fi
  fi
  if ss -ltn "sport = :$port" | tail -n +2 | grep -q .; then
    echo "model port $port is occupied by an unmanaged process" >&2
    exit 1
  fi
  nohup setsid env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    HF_HOME="$EXP_ROOT/runtime/cache/huggingface" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LD_LIBRARY_PATH=/root/data/mica_runtime/conda/mica-py312/lib \
    PATH="$MODEL_VENV/bin:/root/data/mica_runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$MODEL_VENV/bin/vllm" serve "$MODEL_ALIAS" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --host 127.0.0.1 \
      --port "$port" \
      --api-key token-mica \
      --max-model-len 32768 \
      --served-model-name "$SERVED_MODEL_NAME" \
      --gpu-memory-utilization 0.90 \
      --max-num-seqs 8 \
      --dtype bfloat16 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --seed 20260727 \
      >> "$RUN_ROOT/services/gpu$gpu/server.log" 2>&1 </dev/null 8>&- 9>&- &
  printf '%s\n' "$!" > "$RUN_ROOT/services/gpu$gpu/server.pid"
done

for gpu in "${GPU_IDS[@]}"; do
  port="$((8010 + gpu))"
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
       "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      break
    fi
    pid="$(cat "$RUN_ROOT/services/gpu$gpu/server.pid")"
    kill -0 "$pid" 2>/dev/null || break
    sleep 5
  done
  curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/health" >/dev/null
  curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/v1/models" | grep -Fq "$SERVED_MODEL_NAME"
  python3 "$REPO_ROOT/scripts/smoke_openai_tool_server.py" \
    --base-url "http://127.0.0.1:$port/v1" --model "$SERVED_MODEL_NAME"
done

HOST_IP="$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -1)"
test -n "$HOST_IP"
command -v socat >/dev/null
printf '%s\n' "$HOST_IP" > "$PROXY_ROOT/host-ip"

for gpu in "${GPU_IDS[@]}"; do
  source_port="$((8010 + gpu))"
  proxy_port="$((8110 + gpu))"
  pid_file="$PROXY_ROOT/gpu$gpu.pid"
  log_file="$PROXY_ROOT/gpu$gpu.log"
  old_pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null && \
     ps -p "$old_pid" -o args= | grep -Fq "TCP4-LISTEN:$proxy_port"; then
    continue
  fi
  if ss -ltn "sport = :$proxy_port" | tail -n +2 | grep -q .; then
    echo "proxy port $proxy_port is occupied by an unmanaged process" >&2
    exit 1
  fi
  nohup setsid socat \
    "TCP4-LISTEN:$proxy_port,bind=$HOST_IP,reuseaddr,fork" \
    "TCP4:127.0.0.1:$source_port" \
    > "$log_file" 2>&1 </dev/null &
  printf '%s\n' "$!" > "$pid_file"
done

for gpu in "${GPU_IDS[@]}"; do
  proxy_port="$((8110 + gpu))"
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 "http://$HOST_IP:$proxy_port/health" >/dev/null; then
      break
    fi
    sleep 1
  done
  curl -fsS --max-time 2 "http://$HOST_IP:$proxy_port/health" >/dev/null

  MICA_LLM_MODEL="openai/$SERVED_MODEL_NAME" \
  MICA_LLM_BASE_URL="http://$HOST_IP:$proxy_port/v1" \
  MICA_LLM_API_KEY=token-mica \
  LITELLM_LOCAL_MODEL_COST_MAP=true \
    "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/repro/render_llm_config.py" \
      --output "$RUN_ROOT/config/llm.gpu$gpu.json" >/dev/null
  "$REPO_ROOT/.venv/bin/python" - "$RUN_ROOT/config/llm.gpu$gpu.json" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["reasoning_effort"] = "high"
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.chmod(path, 0o600)
assert payload["temperature"] == 1.0
assert payload["top_p"] == 0.95
assert "top_k" not in payload
assert payload["max_output_tokens"] == 8192
assert payload["timeout"] == 900
assert payload["reasoning_effort"] == "high"
PY
done

"$REPO_ROOT/.venv/bin/python" - "$RUN_ROOT/protocol.json" "$OCI_RECORD_ROOT" "$EXPECTED_INSTANCES" <<'PY'
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

record_root = Path(sys.argv[2])
prefixes = Counter()
for record in record_root.glob("*.digest"):
    fields = record.read_text(encoding="utf-8").split()
    if len(fields) < 2:
        continue
    tag = fields[1].split(":", 1)[-1]
    prefixes[tag.split("-sweb.eval.x86_64.", 1)[0]] += 1

payload = {
    "schema_version": 2,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "dataset": "SWE-bench_Lite",
    "split": "test",
    "instances": int(sys.argv[3]),
    "model": "/root/data/models/Qwen3.5-9B",
    "model_revision": "Qwen/Qwen3.5-9B imported protocol lineage c2022362",
    "architecture": "Qwen3_5ForConditionalGeneration",
    "method": "act_only_baseline",
    "agent_skills": False,
    "agent_tracer_v2": False,
    "llm_as_judge": False,
    "adamast": False,
    "mica": False,
    "feedback": False,
    "rewind": False,
    "delegation": False,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": None,
    "max_output_tokens": 8192,
    "timeout_seconds": 900,
    "reasoning_effort": "high",
    "seed": 20260727,
    "condenser": {"enabled": True, "max_size": 240, "keep_first": 2},
    "critic": "finish_with_production_patch",
    "critic_note": "Deterministic finish/patch validity check; not LLM-as-Judge.",
    "n_critic_runs": 1,
    "max_iterations": 500,
    "max_retries_per_command": 0,
    "execution": "two_single_gpu_vllm_replicas_durable_oci_rolling_baseline_completion",
    "vllm_max_model_len": 32768,
    "vllm_max_num_seqs": 8,
    "vllm_gpu_memory_utilization": 0.90,
    "vllm_dtype": "bfloat16",
    "vllm_prefix_caching": True,
    "vllm_chunked_prefill": True,
    "vllm_tool_call_parser": "qwen3_xml",
    "durable_agent_image_prefixes_at_launch": dict(sorted(prefixes.items())),
    "workspace_image": "durable OCI agent layer over the official SWE-bench case image",
    "container_launch_transport": "docker_buildkit_host_network_fallback",
    "docker_containers_api_available": False,
    "parameter_source": "scripts/start_qwen35_9b_services_and_workers_20260801.sh plus imported generation metadata",
    "parameter_resolution_note": "Continuation preserves the original Qwen3.5-9B baseline parameters: max_iterations=500, temperature=1.0, top_p=0.95, max_output_tokens=8192, reasoning_effort=high.",
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

if [[ -z "${DOCKER_HOST:-}" ]]; then
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$docker_socket" ]] && export DOCKER_HOST="unix://$docker_socket"
fi
export DOCKER_API_VERSION="${DOCKER_API_VERSION:-1.45}"
docker info >/dev/null
mkdir -p "$RUN_ROOT/preflight"
"$REPO_ROOT/scripts/persist_swebench_lite_agent_images.sh" list \
  > "$RUN_ROOT/preflight/durable-ready.txt"
durable_count="$(wc -l < "$RUN_ROOT/preflight/durable-ready.txt" | tr -d ' ')"
(( durable_count > 0 ))
"$REPO_ROOT/scripts/persist_swebench_lite_agent_images.sh" verify \
  "$RUN_ROOT/preflight/durable-ready.txt" 0 \
  > "$RUN_ROOT/preflight/durable-verify.log"
"$REPO_ROOT/.venv/bin/python" - \
  "$RUN_ROOT/preflight/durable-oci-readiness.json" \
  "$RUN_ROOT/preflight/durable-ready.txt" \
  "$MASTER_SELECT" "$EXPECTED_INSTANCES" <<'PY'
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

output = Path(sys.argv[1])
durable = Path(sys.argv[2])
master = Path(sys.argv[3])
expected_instances = int(sys.argv[4])
durable_ids = [line for line in durable.read_text().splitlines() if line]
master_ids = [line for line in master.read_text().splitlines() if line]
assert len(master_ids) == expected_instances and len(master_ids) == len(set(master_ids))
assert durable_ids
if expected_instances == 300:
    assert set(durable_ids) <= set(master_ids)
else:
    missing_durable = sorted(set(master_ids) - set(durable_ids))
    assert not missing_durable, (
        f"{len(missing_durable)} selected rerun cases lack durable OCI archives: "
        f"{missing_durable[:10]}"
    )
free_gib = shutil.disk_usage(output.parent).free / 1024**3
assert free_gib >= 120, f"output filesystem has only {free_gib:.1f} GiB free"
payload = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "status": "ok",
    "mode": "durable_oci_rolling",
    "reason": "The canonical loaded-image lock is inapplicable because images are restored one case at a time.",
    "master_count": len(master_ids),
    "master_sha256": hashlib.sha256(master.read_bytes()).hexdigest(),
    "durable_verified_count": len(durable_ids),
    "durable_select_sha256": hashlib.sha256(durable.read_bytes()).hexdigest(),
    "output_free_gib": round(free_gib, 2),
    "model_health": "authenticated health and native tool-call smoke passed on both replicas",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

for gpu in "${WORKER_GPU_IDS[@]}"; do
  port="$((8010 + gpu))"
  worker_root="$RUN_ROOT/workers/gpu$gpu"
  mkdir -p "$worker_root"
  old="$(cat "$worker_root/worker.pid" 2>/dev/null || true)"
  if [[ -n "$old" ]] && kill -0 "$old" 2>/dev/null; then
    echo "gpu$gpu worker already running pid=$old"
    continue
  fi
  nohup setsid env \
    REPO_ROOT="$REPO_ROOT" \
    EXP_ROOT="$EXP_ROOT" \
    RUN_ID="$RUN_ID" \
    MODEL_ALIAS="$MODEL_ALIAS" \
    MODEL_LABEL="$MODEL_LABEL" \
    LLM_MODEL="openai/$SERVED_MODEL_NAME" \
    MAX_ITERATIONS=500 \
    MASTER_SELECT="$MASTER_SELECT" \
    EXPECTED_INSTANCES="$EXPECTED_INSTANCES" \
    EXPECTED_RUNTIME_WORKERS="$EXPECTED_RUNTIME_WORKERS_LAUNCH" \
    MICA_SERIALIZE_BUILDKIT_RUNTIME="$SERIALIZE_BUILDKIT_RUNTIME_LAUNCH" \
    "$WORKER" "$gpu" "$port" \
    > "$worker_root/worker.log" 2>&1 </dev/null 8>&- 9>&- &
  printf '%s\n' "$!" > "$worker_root/worker.pid"
  echo "gpu$gpu worker started pid=$! port=$port"
done

printf 'updated_at=%s\nstate=running\nrun_id=%s\nexpected_instances=%s\nmaster_select=%s\nmodel_gpus=0,1\nworker_gpus=%s\nworker_mode=%s\n' \
  "$(date -Is)" "$RUN_ID" "$EXPECTED_INSTANCES" "$MASTER_SELECT" \
  "$WORKER_GPU_CSV" "$WORKER_MODE" \
  > "$RUN_ROOT/launcher.status"
