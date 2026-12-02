#!/usr/bin/env bash
set -uo pipefail
CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b
TRAINED=/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b/swe_lite
CONFIG="$BASE/runtime_stack/runtime/qwen35-4b-swe-lite-formal.yaml"
CALIBRATION="$BASE/new_l2_calibration/frozen_multisignal_gate.json"
KNOWLEDGE="$BASE/new_l2_knowledge"
SELECT=/root/MICA/code_ready/data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt
TASKS="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
ARM=${1:-all}
socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$socket" && -s "$CONFIG" && -s "$CALIBRATION" ]] || exit 3
mkdir -p "$BASE/runtime"
exec 9>"$BASE/runtime/new-l2-launcher.lock"; flock -w 20 9 || exit 0

count_done() { /usr/bin/python3 -S - "$1" <<'PY'
import json,sys
from pathlib import Path
d={};p=Path(sys.argv[1])
if p.is_file():
 for x in p.read_text(errors='replace').splitlines():
  try:r=json.loads(x)
  except:continue
  if r.get('task_id'):d[r['task_id']]=r
print(sum(
 r.get('generation_complete') is True
 and (bool(str(r.get('final_patch') or '').strip()) or r.get('terminal_unresolved') is True)
 for r in d.values()
))
PY
}
alive(){ local p; p=$(cat "$1" 2>/dev/null||true); [[ "$p" =~ ^[0-9]+$ ]]&&kill -0 "$p" 2>/dev/null; }
start_lane(){
 local name=$1 method=$2 model=$3 lane=$4
 local root="$BASE/$1/lanes/lane$4" pid="$BASE/$1/lanes/lane$4/worker.pid"
 [[ -f "$BASE/$name/STOP_AFTER_CURRENT_CASE" ]]&&return 0
 [[ -s "$BASE/DISJOINT_LANES.json" && -s "$root/runtime_config.yaml" ]]||return 3
 alive "$pid"&&return 0
 (( $(count_done "$root/generation/results.jsonl") >= 75 ))&&return 0
 mkdir -p "$root/generation"
 cd "$CODE"||exit 1
 nohup setsid env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
  MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 MICA_DIRECT_OCI_TESTBED=1 \
  MICA_DIND_RUNTIME_LOCK="$LOCK" MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
  MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
  MICA_PROTOCOL_REVISION=qwen35_4b_new_l2_test150_transactional_20260916_v1 \
  MICA_PARALLEL_MI_PROBES=1 MICA_DIND_READY_TIMEOUT=300 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1 \
  LITELLM_LOCAL_MODEL_COST_MAP=true PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
  "$PY" "$CODE/scripts/run_new_l2_swe_lite.py" --method "$method" --config "$root/runtime_config.yaml" \
   --select "$SELECT" --tasks "$TASKS" --output-dir "$root/generation" \
   --calibration "$CALIBRATION" --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" \
   --knowledge-library "$KNOWLEDGE/reused_mi_skills_inventory.json" \
   --knowledge-manifest "$KNOWLEDGE/reused_mi_skills_manifest.json" \
   --expected-count 150 --model-id qwen35-4b --dataset-id swe_lite --model-name "$model" \
   --max-empty-patch-retries "${L2_MAX_EMPTY_PATCH_RETRIES:-3}" \
   --worker-index "$lane" --worker-count 2 \
   --stop-file "$BASE/$name/STOP_AFTER_CURRENT_CASE" >>"$root/worker.log" 2>&1 </dev/null 9>&- &
 printf '%s\n' "$!" >"$pid"
}
start_arm(){ start_lane "$1" "$2" "$3" 0; start_lane "$1" "$2" "$3" 1; }
case "$ARM" in
 l2_agentracer) start_arm new_l2_agentracer L2-AgentTracer qwen35-4b-new-l2-agentracer-test150;;
 l2_llm_judge) start_arm new_l2_llm_judge L2-LLMJudge qwen35-4b-new-l2-llmjudge-test150;;
 all) start_arm new_l2_agentracer L2-AgentTracer qwen35-4b-new-l2-agentracer-test150; start_arm new_l2_llm_judge L2-LLMJudge qwen35-4b-new-l2-llmjudge-test150;;
 *) exit 2;;
esac
