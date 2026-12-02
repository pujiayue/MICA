#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:?usage: $0 agentracer|llmjudge}"
[[ "$BACKEND" == agentracer || "$BACKEND" == llmjudge ]] || exit 2
CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b
V5="${MICA_L1_V5_ROOT:-/root/data/mica_experiments/yingboyun_qwen35_9b_l1_best_of_v3_v4_v5_20260924}"
TRAINED="$BASE/skills_training/artifacts/qwen35_9b/swe_lite"
CONFIG="$BASE/runtime_stack/runtime/qwen35-9b-swe-lite-formal.yaml"
CALIBRATION="$BASE/calibration/frozen_multisignal_gate.json"
SELECT="${MICA_L1_V5_SELECT:-$V5/$BACKEND/selected_both_failed.json}"
TRAJECTORIES="$SOURCE/frozen/trajectories"
DIAGNOSIS="$BASE/frozen_localizations/${BACKEND}.jsonl"
DIR="$V5/$BACKEND"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DOCKER_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
REPO_CACHE=/root/data1/mica_runtime/cache/swebench_repos
if [[ "$BACKEND" == agentracer ]]; then
  METHOD=L1-AgentTracer
  LOCATOR=tracerv2
else
  METHOD=L1-LLMJudge
  LOCATOR=llm_judge
fi
mkdir -p "$DIR/generation" "$DIR/rewind" "$REPO_CACHE"
exec 9>"$DIR/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$DIR/launcher.pid"
trap 'rm -f "$DIR/launcher.pid"' EXIT
for required in "$TRAINED/frozen_manifest.json" "$CONFIG" "$CALIBRATION" \
  "$SELECT" "$DIAGNOSIS" "$TRAJECTORIES"; do
  [[ -s "$required" ]] || { echo "missing $required" >&2; exit 3; }
done

progress() {
  /usr/bin/python3 -S - "$SELECT" "$DIR/generation/results.jsonl" <<'PY'
import json,sys
from pathlib import Path
selected=set(json.load(open(sys.argv[1])))
latest={}
p=Path(sys.argv[2])
if p.is_file():
 for line in p.read_text(errors='replace').splitlines():
  try: r=json.loads(line)
  except json.JSONDecodeError: continue
  if r.get('task_id') in selected: latest[r['task_id']]=r
def valid(row):
 if row.get('ca_analysis_failed') or str(row.get('final_failure_reason') or '').lower() in {'infrastructure','empty_patch_retry_required'}: return False
 for rr in reversed(row.get('rounds') or []):
  q=Path(str(rr.get('new_trajectory_path') or ''))
  if not q.is_file(): continue
  for line in q.read_text(errors='replace').splitlines():
   try: item=json.loads(line)
   except json.JSONDecodeError: continue
   if item.get('record_type')=='finish' and str(item.get('final_patch') or '').strip(): return True
 return False
print(f"{sum(valid(row) for row in latest.values())}/{len(selected)}")
PY
}

while true; do
  current="$(progress)"
  [[ "${current%/*}" -ge "${current#*/}" ]] && break
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || { sleep 30; continue; }
  cd "$CODE"
  set +e
  env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
    MICA_REPO_CACHE="$REPO_CACHE" \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_DIRECT_OCI_TESTBED=1 MICA_DIND_RUNTIME_LOCK="$DOCKER_LOCK" \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
    MICA_PROTOCOL_REVISION="${MICA_L1_V5_PROTOCOL:-qwen35_9b_l1_v5_validator_grounded_20260924}" \
    MICA_PARALLEL_MI_PROBES=1 MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
    MICA_SERVING_PRECISION=bf16 MICA_SERVING_TP_SIZE=1 MICA_ACT_PHYSICAL_GPUS=0 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
    PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
    "$PY" scripts/run_ca_rewind_loop_v5.py --config "$CONFIG" --traj-dir "$TRAJECTORIES" \
      --swebench-only --max-rounds 3 --act-max-iterations 500 --rewind-temperature 1.0 \
      --output-dir "$DIR/generation" --rewind-output-dir "$DIR/rewind" \
      --task-file "$SELECT" \
      --task-metadata "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "${MICA_L1_V5_EXP_TAG:-qwen35-9b-${BACKEND}-v5-both-failed}" \
      --locator "$LOCATOR" --method-contract "$METHOD" \
      --reuse-localizations-from "$DIAGNOSIS" \
      --mi-calibration "$CALIBRATION" --skill-min-similarity 0.28 \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      >> "$DIR/worker.log" 2>&1
  rc=$?
  set -e
  printf '%s rc=%s valid=%s\n' "$(date -Is)" "$rc" "$(progress)" >> "$DIR/launcher.log"
  sleep 15
done
