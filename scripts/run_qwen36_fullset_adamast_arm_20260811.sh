#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
MODEL_KEY="${1:-qwen36_35b_a3b}"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PY="$BENCH/.venv/bin/python"
PROTOCOL="$PROJECT/data/splits/fullset_method_protocol_20260810"
TRAINED="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
TAXONOMY="$TRAINED/taxonomy/adaptive_taxonomy.json"
FORBIDDEN="$TRAINED/taxonomy/swe_full800_forbidden.txt"
OUT="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/${MODEL_KEY}/adamast_inspired"
if [[ "$MODEL_KEY" == qwen35_9b ]]; then
  CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen35_remote_gpu1.yaml"
  RUN_TAG=qwen35
else
  CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8014_official_unresolved.yaml"
  RUN_TAG=qwen36
fi

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export XDG_CACHE_HOME="/new_disk1/jiayue_pu_data/user_cache/xdg"
export HF_HOME="/new_disk1/jiayue_pu_data/user_cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python-bytecode"
export OPENHANDS_DOCKER_START_LOCK="/tmp/openhands-docker-start.lock"
export OPENHANDS_HEALTH_REQUEST_TIMEOUT="5"
export NO_PROXY="localhost,127.0.0.1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENHANDS_SUPPRESS_BANNER=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$OUT/logs"

[[ -s "$TAXONOMY" && -s "$FORBIDDEN" ]] || {
  printf 'AdaMAST requires the frozen zero-overlap taxonomy: %s\n' "$TAXONOMY" >&2
  exit 4
}

binary_count() {
  "$PY" - "$1" <<'PY'
import json
import pathlib
import sys

count = 0
for path in pathlib.Path(sys.argv[1]).glob("*/status.json"):
    try:
        status = json.loads(path.read_text()).get("status")
    except (OSError, json.JSONDecodeError):
        continue
    count += status in {"resolved", "unresolved"}
print(count)
PY
}

materialize_statuses() {
  "$PY" - "$1" "$2" <<'PY'
import json
import os
import pathlib
import sys

root, output = map(pathlib.Path, sys.argv[1:])
rows = {}
for path in root.glob("*/status.json"):
    try:
        row = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    instance_id = str(row.get("instance_id") or "")
    status = str(row.get("status") or "")
    if instance_id and status in {"resolved", "unresolved"}:
        rows[instance_id] = status
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
temporary.write_text("".join(
    json.dumps({"instance_id": key, "status": rows[key],
                "source": "official SWE-bench evaluator"}, sort_keys=True) + "\n"
    for key in sorted(rows)
))
os.replace(temporary, output)
PY
}

run_dataset() {
  local short="$1" dataset="$2" expected="$3" select="$4" tasks="$5"
  local arm="$OUT/$short" generation="$arm/generation" eval_root="$arm/official_eval"
  mkdir -p "$generation" "$eval_root"
  if ! pgrep -af "follow_swebench_official_predictions.py.*--eval-root $eval_root" \
      >/dev/null; then
    nohup env DOCKER_HOST="$DOCKER_HOST" XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
      "$PY" -u "$PROJECT/scripts/follow_swebench_official_predictions.py" \
        --predictions "$generation/predictions.jsonl" --select "$select" \
        --dataset "$dataset" --eval-root "$eval_root" \
        --run-id-prefix "${RUN_TAG}_adamast_${short}" --poll-seconds 30 \
        >"$arm/official_eval.log" 2>&1 </dev/null &
  fi
  while true; do
    "$PY" "$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py" \
      --config "$CONFIG" --tasks-json "$tasks" --test-ids "$select" \
      --forbidden-test-ids "$FORBIDDEN" --taxonomy "$TAXONOMY" \
      --output-dir "$generation" --benchmark "$short" \
      --infrastructure-retries 2 \
      >>"$arm/generation.log" 2>&1 || true
    generated=$(jq -s 'map(select((.generation_error // "") == ""))
      | unique_by(.instance_id) | length' "$generation/predictions.jsonl" 2>/dev/null || echo 0)
    [[ "$generated" == "$expected" ]] && break
    sleep 60
  done
  while [[ "$(binary_count "$eval_root")" != "$expected" ]]; do sleep 60; done
  materialize_statuses "$eval_root" "$arm/official/status.jsonl"
}

run_dataset swe_verified princeton-nlp/SWE-bench_Verified 500 \
  "$PROTOCOL/swe_verified_full500.txt" "$PROJECT/data/swebench_verified_tasks.json"
run_dataset swe_lite princeton-nlp/SWE-bench_Lite 300 \
  "$PROTOCOL/swe_lite_full300.txt" "$PROJECT/data/swebench_lite_tasks.json"
touch "$OUT/.swe_complete"
