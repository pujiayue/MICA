#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:?usage: $0 agentracer|llmjudge}"
[[ "$BACKEND" == agentracer || "$BACKEND" == llmjudge ]] || exit 2
CODE=/root/MICA/code_ready
BASE=/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921
SOURCE="$BASE/frozen_source"
TRAINED=/root/data1/experiments/qwen36_35b_a3b_skills_training/artifacts/qwen36_35b_a3b/swe_lite
CONFIG="${MICA_L1_CONFIG:-$CODE/configs/yingboyun_qwen36_35b_a3b_new_l1.yaml}"
CALIBRATION="$BASE/calibration/frozen_multisignal_gate.json"
CACHE="$BASE/frozen_mi_cache"
SELECT="${MICA_L1_TASK_FILE:-$SOURCE/unresolved.json}"
TRAJECTORIES="$SOURCE/trajectories"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DOCKER_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/qwen36-docker-runtime.lock
if [[ "$BACKEND" == agentracer ]]; then
  METHOD=L1-AgentTracer
  LOCATOR=tracerv2
  DIAGNOSIS="$SOURCE/diagnoses/agenttracer/results.jsonl"
else
  METHOD=L1-LLMJudge
  LOCATOR=llm_judge
  DIAGNOSIS="$SOURCE/diagnoses/llm_judge/results.jsonl"
fi
DIR="${MICA_L1_OUTPUT_DIR:-$BASE/new_l1_${BACKEND}}"
EXPECTED="$(/usr/bin/python3 -S - "$SELECT" <<'PY'
import json,sys
tasks=json.load(open(sys.argv[1]))
assert isinstance(tasks,list) and len(tasks)==len(set(tasks)) and tasks
print(len(tasks))
PY
)"
mkdir -p "$DIR/generation" "$DIR/rewind"
exec 9>"$DIR/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$DIR/launcher.pid"
trap 'rm -f "$DIR/launcher.pid"' EXIT
for required in "$TRAINED/frozen_manifest.json" "$TRAINED/ARTIFACT_AUDIT.json" \
  "$CACHE/manifest.json" "$CONFIG" "$CALIBRATION" "$SELECT" "$DIAGNOSIS" \
  "$TRAJECTORIES"; do
  [[ -s "$required" ]] || { echo "missing $required" >&2; exit 3; }
done

valid_count() {
  /usr/bin/python3 -S - "$SELECT" "$DIR/generation/results.jsonl" <<'PY'
import json,sys
from pathlib import Path
selected=set(json.load(open(sys.argv[1]))); latest={}; p=Path(sys.argv[2])
if p.is_file():
 for line in p.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r.get('task_id') in selected:latest[r['task_id']]=r
def valid(row):
 if row.get('ca_analysis_failed') or str(row.get('final_failure_reason') or '').lower() in {'infrastructure','empty_patch_retry_required'}:return False
 for rr in reversed(row.get('rounds') or []):
  path=Path(str(rr.get('new_trajectory_path') or ''))
  if not path.is_file():continue
  for line in path.read_text(errors='replace').splitlines():
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   if r.get('record_type')=='finish' and str(r.get('final_patch') or '').strip():return True
 return False
print(sum(valid(row) for row in latest.values()))
PY
}

while (( $(valid_count) < EXPECTED )); do
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || { sleep 30; continue; }
  cd "$CODE"
  set +e
  env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_DIRECT_OCI_TESTBED=1 MICA_DIND_RUNTIME_LOCK="$DOCKER_LOCK" \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
    MICA_PROTOCOL_REVISION=qwen36_new_l1_paired_cached_direct_mi_20260921_v1 \
    MICA_FROZEN_MI_CACHE="$CACHE" MICA_PARALLEL_MI_PROBES=1 \
    MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
    MICA_SERVING_PRECISION=bf16 MICA_SERVING_TP_SIZE=2 \
    MICA_ACT_PHYSICAL_GPUS="${MICA_ACT_PHYSICAL_GPUS:-0,1}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=true PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
    "$PY" scripts/run_ca_rewind_loop.py --config "$CONFIG" \
      --traj-dir "$TRAJECTORIES" --swebench-only --max-rounds 3 \
      --act-max-iterations 500 --rewind-temperature 1.0 \
      --output-dir "$DIR/generation" --rewind-output-dir "$DIR/rewind" \
      --task-file "$SELECT" \
      --task-metadata "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "qwen36-35b-a3b-${BACKEND}-test64" \
      --locator "$LOCATOR" --method-contract "$METHOD" \
      --reuse-localizations-from "$DIAGNOSIS" \
      --mi-calibration "$CALIBRATION" --skill-min-similarity 0.28 \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      >>"$DIR/worker.log" 2>&1
  rc=$?
  set -e
  printf '%s rc=%s valid=%s/%s\n' "$(date -Is)" "$rc" "$(valid_count)" "$EXPECTED" >>"$DIR/launcher.log"
  sleep 15
done
