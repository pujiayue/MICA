#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
EXP_ROOT="${EXP_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300}"
RUN_ID="${RUN_ID:-gptoss20b-swe-lite-full300-pure-act-rolling-seed20260727}"
RUN_ROOT="$EXP_ROOT/baseline/$RUN_ID"
WORKER="$REPO_ROOT/scripts/run_gptoss20b_pure_act_rolling_worker.sh"
MASTER_SELECT="$EXP_ROOT/preparation/select/swe_lite_full300.txt"

mkdir -p "$RUN_ROOT/config" "$RUN_ROOT/services" "$RUN_ROOT/workers" "$RUN_ROOT/state"
test -x "$WORKER"
test -s "$MASTER_SELECT"
test "$(grep -cve '^[[:space:]]*$' "$MASTER_SELECT")" -eq 300
unset MICA_LLM_CUSTOM_TOKENIZER

python3 - <<'PY'
import json
from pathlib import Path

config = json.load(open('/root/data/gpt-oss-20b/config.json'))
assert config['model_type'] == 'gpt_oss'
assert config['architectures'] == ['GptOssForCausalLM']
assert config['num_hidden_layers'] == 24
assert config['num_local_experts'] == 32
PY

WORKSPACE_LLM_HOST_IP="$($REPO_ROOT/scripts/start_gptoss20b_vllm_sidecar_proxies.sh)"
export MICA_WORKSPACE_LLM_HOST_IP="$WORKSPACE_LLM_HOST_IP"

for gpu in 0 1 2 3; do
  port=$((8010 + gpu))
  proxy_port=$((8110 + gpu))
  curl -fsS --max-time 3 -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/health" >/dev/null
  MICA_LLM_MODEL='openai//root/data/gpt-oss-20b' \
  MICA_LLM_BASE_URL="http://$WORKSPACE_LLM_HOST_IP:$proxy_port/v1" \
  MICA_LLM_API_KEY=token-mica \
    "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/repro/render_llm_config.py" \
      --output "$RUN_ROOT/config/llm.gpu$gpu.json" >/dev/null
done

"$REPO_ROOT/.venv/bin/python" - "$RUN_ROOT/protocol.json" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

payload = {
    'schema_version': 1,
    'created_at': datetime.now(timezone.utc).isoformat(),
    'dataset': 'SWE-bench_Lite',
    'split': 'test',
    'instances': 300,
    'model': '/root/data/gpt-oss-20b',
    'architecture': 'GptOssForCausalLM',
    'method': 'pure_act_baseline',
    'agent_skills': False,
    'agent_tracer_v2': False,
    'llm_as_judge': False,
    'adamast': False,
    'mica': False,
    'feedback': False,
    'rewind': False,
    'delegation': False,
    'condenser': False,
    'critic': 'pass',
    'n_critic_runs': 1,
    'tool_preset': 'default',
    'max_iterations': 500,
    'image_tag_prefix': 'unknown-9e7aeb6',
    'execution': 'four_gpu_rolling_over_prebuilt_official_cases',
    'workspace_image': 'prebuilt agent layer over the official SWE-bench case image',
    'container_launch_transport': 'docker_buildkit_host_network_fallback',
    'docker_containers_api_available': False,
    'workspace_llm_endpoint': 'main-container TCP proxy to per-GPU loopback vLLM',
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
PY

for gpu in 0 1 2 3; do
  port=$((8010 + gpu))
  worker_root="$RUN_ROOT/workers/gpu$gpu"
  mkdir -p "$worker_root"
  if [[ -s "$worker_root/worker.pid" ]]; then
    old=$(cat "$worker_root/worker.pid")
    if kill -0 "$old" 2>/dev/null; then
      echo "gpu$gpu worker already running pid=$old"
      continue
    fi
  fi
  nohup setsid "$WORKER" "$gpu" "$port" \
    > "$worker_root/worker.log" 2>&1 </dev/null &
  echo "$!" > "$worker_root/worker.pid"
  echo "gpu$gpu worker started pid=$! port=$port"
done

printf 'updated_at=%s\nstate=running\nrun_id=%s\n' \
  "$(date -Is)" "$RUN_ID" > "$RUN_ROOT/launcher.status"
