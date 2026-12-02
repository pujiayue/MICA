#!/usr/bin/env bash
set -euo pipefail

LANE="${1:?usage: $0 tail0-or-tail1}"
[[ "$LANE" == tail0 || "$LANE" == tail1 ]] || exit 2
CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b
TRAINED=/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b/swe_lite
CONFIG="$BASE/new_l1_tasks/agentracer_runtime_config.yaml"
ACT_PHYSICAL_GPU=0
if [[ "$LANE" == tail1 ]]; then
  CONFIG="$BASE/new_l1_tasks/agentracer_gpu1_runtime_config.yaml"
  ACT_PHYSICAL_GPU=1
fi
CALIBRATION="$BASE/new_l2_calibration/frozen_multisignal_gate.json"
TASK_JSON="$BASE/new_l1_tasks/agentracer_${LANE}.json"
TRAJ_DIR="$SOURCE/frozen/trajectories"
DIAG="$SOURCE/frozen/diagnoses/agenttracer_v2.jsonl"
DIR="$BASE/new_l1_agentracer/lanes/$LANE"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
mkdir -p "$DIR/generation" "$DIR/rewind"
exec 9>"$DIR/launcher.lock"; flock -n 9 || exit 0
printf '%s\n' "$$" >"$DIR/launcher.pid"
trap 'rm -f "$DIR/launcher.pid"; exit 0' TERM INT
trap 'rm -f "$DIR/launcher.pid"' EXIT
for path in "$CONFIG" "$CALIBRATION" "$TASK_JSON" "$DIAG"; do [[ -s "$path" ]] || exit 3; done

count_valid() {
  /usr/bin/python3 -S - "$TASK_JSON" "$DIR/generation/results.jsonl" <<'PY'
import json,sys
from pathlib import Path
ids=set(json.loads(Path(sys.argv[1]).read_text())); latest={}
p=Path(sys.argv[2])
if p.is_file():
 for line in p.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except Exception:continue
  if r.get('task_id') in ids:latest[r['task_id']]=r
def patch(row):
 for rr in reversed(row.get('rounds') or []):
  q=Path(str(rr.get('new_trajectory_path') or ''))
  if not q.is_file():continue
  value=''
  for line in q.read_text(errors='replace').splitlines():
   try:x=json.loads(line)
   except Exception:continue
   if x.get('record_type')=='finish':value=str(x.get('final_patch') or '')
  if value.strip():return True
 return False
print(sum(patch(r) and not r.get('ca_analysis_failed') and str(r.get('final_failure_reason') or '').lower() not in {'infrastructure','empty_patch_retry_required'} for r in latest.values()))
PY
}

EXPECTED="$(/usr/bin/python3 -S -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$TASK_JSON")"
while (( $(count_valid) < EXPECTED )); do
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  [[ -n "$socket" ]] || { sleep 30; continue; }
  set +e
  cd "$CODE"
  env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_DIRECT_OCI_TESTBED=1 MICA_DIND_RUNTIME_LOCK="$LOCK" \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
    MICA_PROTOCOL_REVISION=qwen35_4b_new_l1_paired_feedback_20260916_v1 \
    MICA_PARALLEL_MI_PROBES=1 MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 \
    MICA_SERVING_PRECISION=bfloat16 MICA_SERVING_TP_SIZE=1 MICA_ACT_PHYSICAL_GPUS="$ACT_PHYSICAL_GPU" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=true PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
    "$PY" scripts/run_ca_rewind_loop.py --config "$CONFIG" --traj-dir "$TRAJ_DIR" \
      --swebench-only --max-rounds 3 --act-max-iterations 500 --rewind-temperature 1.0 \
      --output-dir "$DIR/generation" --rewind-output-dir "$DIR/rewind" \
      --task-file "$TASK_JSON" \
      --task-metadata "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "qwen35-4b-agentracer-${LANE}-test75" \
      --locator tracerv2 --method-contract L1-AgentTracer --reuse-localizations-from "$DIAG" \
      --mi-calibration "$CALIBRATION" --skill-min-similarity 0.28 \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      2>&1 | tee -a "$DIR/worker.log"
  set -e
  sleep 15
done
