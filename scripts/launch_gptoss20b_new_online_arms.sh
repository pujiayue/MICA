#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
PARENT_BASE=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917
BASE=${L2_RUN_ROOT:-$PARENT_BASE}
COMPARISON=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
TRAINED=/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite
CONFIG=${L2_CONFIG:-$PARENT_BASE/runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml}
CALIBRATION=${L2_CALIBRATION:-$PARENT_BASE/new_l2_calibration/frozen_multisignal_gate.json}
KNOWLEDGE="$BASE/new_l2_knowledge"
SELECT="$COMPARISON/frozen/test150.txt"
TASKS="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DIND_RUNTIME_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
ARM=${1:-all}

SOCK="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$SOCK" ]] || { printf '%s no DinD socket\n' "$(date -Is)"; exit 1; }
[[ -s "$CONFIG" ]] || { printf '%s missing config %s\n' "$(date -Is)" "$CONFIG"; exit 1; }
[[ -s "$CALIBRATION" ]] || {
  printf '%s waiting for frozen multi-signal calibration %s\n' "$(date -Is)" "$CALIBRATION"
  exit 3
}

mkdir -p "$BASE/runtime" "$KNOWLEDGE"
exec 9>"$BASE/runtime/new-l2-launcher.lock"
flock -w 20 9 || exit 0

"$PY" "$CODE/scripts/freeze_authorized_reused_mi_skills.py" \
  --skills-dir "$TRAINED/skills" \
  --mi-docs-dir "$CODE/docs/mi_doc_library" \
  --source-manifest "$TRAINED/l1_experience/frozen_manifest.json" \
  --output-dir "$KNOWLEDGE" >/dev/null || exit 1

alive() {
  local file=$1 pid
  [[ -s "$file" ]] || return 1
  pid=$(<"$file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
  [[ -r /proc/$pid/stat ]] && [[ "$(awk '{print $3}' /proc/$pid/stat)" != Z ]]
}

count_done() {
  /usr/bin/python3 -S - "$1" <<'PY'
import json, sys
from pathlib import Path
latest={}; p=Path(sys.argv[1])
if p.is_file():
  for line in p.read_text(errors="replace").splitlines():
    try: row=json.loads(line)
    except (json.JSONDecodeError,TypeError): continue
    if row.get("task_id"): latest[str(row["task_id"])]=row
print(sum(
  row.get("generation_complete") is True
  and (
    bool(str(row.get("final_patch") or "").strip())
    or row.get("terminal_unresolved") is True
  )
  for row in latest.values()
))
PY
}

start_lane() {
  local name=$1 method=$2 model_name=$3 lane=$4
  local arm_root="$BASE/$name"
  local root="$BASE/$name/lanes/lane$lane" pid_file="$BASE/$name/lanes/lane$lane/worker.pid" done
  # A drained worker must stay stopped during scoped service maintenance.
  [[ -f "$arm_root/STOP_AFTER_CURRENT_CASE" ]] && return 0
  [[ -s "$BASE/DISJOINT_LANES.json" && -s "$root/owned_cases.json" && -s "$root/runtime_config.yaml" ]] || return 3
  alive "$pid_file" && return 0
  done=$(count_done "$root/generation/results.jsonl")
  if (( done >= 75 )); then
    printf '%s %s lane%s complete=%s/75\n' "$(date -Is)" "$name" "$lane" "$done"
    return 0
  fi
  mkdir -p "$root/generation"
  cd "$CODE" || exit 1
  nohup setsid env \
    DOCKER_HOST="unix://$SOCK" DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_DIRECT_OCI_TESTBED=1 \
    MICA_DIND_RUNTIME_LOCK="$DIND_RUNTIME_LOCK" \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
    MICA_VALIDATION_TMP="$BASE/validation_tmp" \
    MICA_PROTOCOL_REVISION="${L2_PROTOCOL_REVISION:-gptoss20b_new_l2_test150_transactional_20260917_v1}" \
    MICA_L2_LANE_ROOT="$root/generation" \
    MICA_PARALLEL_MI_PROBES=1 MICA_DIND_READY_TIMEOUT=300 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
    PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
    "$PY" "$CODE/scripts/run_new_l2_swe_lite.py" \
      --method "$method" --config "$root/runtime_config.yaml" --select "$SELECT" \
      --tasks "$TASKS" --output-dir "$root/generation" \
      --calibration "$CALIBRATION" --skills-dir "$TRAINED/skills" \
      --memory-dir "$TRAINED/memory" \
      --knowledge-library "$KNOWLEDGE/reused_mi_skills_inventory.json" \
      --knowledge-manifest "$KNOWLEDGE/reused_mi_skills_manifest.json" \
      --expected-count 150 --model-id gptoss-20b --dataset-id swe_lite \
      --model-name "$model_name${L2_MODEL_SUFFIX:-}" \
      --max-empty-patch-retries "${L2_MAX_EMPTY_PATCH_RETRIES:-3}" \
      --worker-index "$lane" --worker-count 2 \
      --stop-file "$arm_root/STOP_AFTER_CURRENT_CASE" \
      >>"$root/worker.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$pid_file"
  printf '%s started %s pid=%s resume=%s/150\n' \
    "$(date -Is)" "$name" "$!" "$done"
}

start_arm() {
  start_lane "$1" "$2" "$3" 0
  start_lane "$1" "$2" "$3" 1
}

case "$ARM" in
  l2_agentracer)
    start_arm new_l2_agentracer L2-AgentTracer gptoss20b-new-l2-agentracer-test150
    ;;
  l2_llm_judge)
    start_arm new_l2_llm_judge L2-LLMJudge gptoss20b-new-l2-llmjudge-test150
    ;;
  all)
    start_arm new_l2_agentracer L2-AgentTracer gptoss20b-new-l2-agentracer-test150
    start_arm new_l2_llm_judge L2-LLMJudge gptoss20b-new-l2-llmjudge-test150
    ;;
  *) printf '%s unknown arm: %s\n' "$(date -Is)" "$ARM"; exit 2 ;;
esac
