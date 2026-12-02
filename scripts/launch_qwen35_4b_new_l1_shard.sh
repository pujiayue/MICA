#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:?usage: $0 agentracer-or-llmjudge lane}"
LANE="${2:?usage: $0 agentracer-or-llmjudge lane}"
# Keep the on-disk/backend slug aligned with the sequence supervisor.  The
# public method name remains AgentTracer, while its existing artifact slug is
# `agentracer` (single `t`).
[[ "$BACKEND" == agentracer || "$BACKEND" == llmjudge ]] || exit 2
[[ "$LANE" == 0 || "$LANE" == 1 ]] || exit 2
CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b
TRAINED=/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b/swe_lite
CONFIG="$BASE/new_l1_tasks/${BACKEND}_runtime_config.yaml"
ACT_PHYSICAL_GPU=0
if [[ "$BACKEND" == llmjudge ]]; then
  ACT_PHYSICAL_GPU=1
  # AgentTracer lane1 has completed, leaving one request slot on the identical
  # GPU0 Qwen replica.  Route one LLMJudge shard there so repository tests in
  # the remaining AgentTracer shard do not leave GPU0 idle.  This changes only
  # serving placement; the frozen locator, model, precision, seed and decoding
  # contract are unchanged.
  if [[ "$LANE" == 0 ]]; then
    CONFIG="$BASE/new_l1_tasks/llmjudge_gpu0_runtime_config.yaml"
    ACT_PHYSICAL_GPU=0
  fi
fi
CALIBRATION="$BASE/new_l2_calibration/frozen_multisignal_gate.json"
TASK_JSON="$BASE/new_l1_tasks/${BACKEND}_lane${LANE}.json"
TRAJ_DIR="$SOURCE/frozen/trajectories"
if [[ "$BACKEND" == agentracer ]]; then
  METHOD=L1-AgentTracer; LOCATOR=tracerv2; DIAG="$SOURCE/frozen/diagnoses/agenttracer_v2.jsonl"
else
  METHOD=L1-LLMJudge; LOCATOR=llm_judge; DIAG="$SOURCE/frozen/diagnoses/llm_as_judge.jsonl"
fi
DIR="$BASE/new_l1_${BACKEND}/lanes/lane${LANE}"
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
  except:continue
  if r.get('task_id') in ids:latest[r['task_id']]=r
def patch(row):
 for rr in reversed(row.get('rounds') or []):
  q=Path(str(rr.get('new_trajectory_path') or ''))
  if not q.is_file():continue
  value=''
  for line in q.read_text(errors='replace').splitlines():
   try:x=json.loads(line)
   except:continue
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
      --exp-tag "qwen35-4b-${BACKEND}-lane${LANE}-test75" \
      --locator "$LOCATOR" --method-contract "$METHOD" --reuse-localizations-from "$DIAG" \
      --mi-calibration "$CALIBRATION" --skill-min-similarity 0.28 \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      2>&1 | tee -a "$DIR/worker.log"
  set -e
  sleep 15
done
