#!/usr/bin/env bash
set -euo pipefail

echo 'Retired: L3 is unchanged pre-case skills injection, not L2 + terminal L1. Use the L3 pre-case supervisor.' >&2
exit 2

MODEL="${1:?usage: $0 gptoss20b-or-qwen35_4b agenttracer-or-llmjudge}"
BACKEND="${2:?usage: $0 gptoss20b-or-qwen35_4b agenttracer-or-llmjudge}"
# Historical directory keys use "agentracer"; accept the fully spelled CLI
# alias too, but keep outputs in the directory read by the sequence supervisor.
[[ "$BACKEND" != agenttracer ]] || BACKEND=agentracer
[[ "$BACKEND" == agentracer || "$BACKEND" == llmjudge ]] || exit 2
CODE=/root/MICA/code_ready
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DIND_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
if [[ "$MODEL" == gptoss20b ]]; then
  BASE=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917
  CONFIG="$BASE/runtime_stack/runtime/gptoss20b-swe-lite-formal.yaml"
  CALIBRATION="$BASE/new_l2_calibration/frozen_multisignal_gate.json"
  TRAINED=/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite
  PRECISION=mxfp4
elif [[ "$MODEL" == qwen35_4b ]]; then
  BASE=/root/data/mica_experiments/yingboyun_qwen35_4b_new_mica_20260916
  CONFIG="$BASE/runtime_stack/runtime/qwen35-4b-swe-lite-formal.yaml"
  CALIBRATION="$BASE/new_l2_calibration/frozen_multisignal_gate.json"
  TRAINED=/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu/skills_training/artifacts/qwen35_4b/swe_lite
  PRECISION=bfloat16
else
  exit 2
fi
if [[ "$BACKEND" == agentracer ]]; then
  METHOD=L1-AgentTracer; LOCATOR=tracerv2
else
  METHOD=L1-LLMJudge; LOCATOR=llm_judge
fi
ROOT="$BASE/new_l3_${BACKEND}"
INPUT="$ROOT/fallback_input"
TASKS="$INPUT/fallback_tasks.json"
TRAJ="$INPUT/input_trajectories"
OUT="$ROOT/fallback"
mkdir -p "$OUT/generation" "$OUT/rewind"
exec 9>"$OUT/launcher.lock"; flock -n 9 || exit 0
printf '%s\n' "$$" >"$OUT/launcher.pid"
trap 'rm -f "$OUT/launcher.pid"; exit 0' TERM INT
trap 'rm -f "$OUT/launcher.pid"' EXIT
for path in "$CONFIG" "$CALIBRATION" "$TASKS" "$INPUT/METHOD_IDENTITY.json"; do [[ -s "$path" ]] || exit 3; done

count_valid(){ /usr/bin/python3 -S - "$TASKS" "$OUT/generation/results.jsonl" <<'PY'
import json,sys
from pathlib import Path
ids=set(json.loads(Path(sys.argv[1]).read_text())); latest={};p=Path(sys.argv[2])
if p.is_file():
 for line in p.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except:continue
  if r.get('task_id') in ids:latest[r['task_id']]=r
def good(r):
 if r.get('ca_analysis_failed') or str(r.get('final_failure_reason') or '').lower() in {'infrastructure','empty_patch_retry_required'}:return False
 for rr in reversed(r.get('rounds') or []):
  q=Path(str(rr.get('new_trajectory_path') or ''))
  if not q.is_file():continue
  patch=''
  for line in q.read_text(errors='replace').splitlines():
   try:x=json.loads(line)
   except:continue
   if x.get('record_type')=='finish':patch=str(x.get('final_patch') or '')
  if patch.strip():return True
 return False
print(sum(good(r) for r in latest.values()))
PY
}
EXPECTED="$(/usr/bin/python3 -S -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$TASKS")"
(( EXPECTED == 0 )) && exit 0
while (( $(count_valid) < EXPECTED )); do
 socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
 [[ -n "$socket" ]] || { sleep 30;continue; }
 set +e
 cd "$CODE"
 env DOCKER_HOST="unix://$socket" DOCKER_API_VERSION=1.45 \
  MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 MICA_DIRECT_OCI_TESTBED=1 \
  MICA_DIND_RUNTIME_LOCK="$DIND_LOCK" MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
  MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
  MICA_PROTOCOL_REVISION="${MODEL}_new_l3_terminal_l1_20260916_v1" MICA_PARALLEL_MI_PROBES=1 \
  MICA_DOCKER_WORKSPACE_ATTEMPTS=6 MICA_DIND_READY_TIMEOUT=300 MICA_SERVING_PRECISION="$PRECISION" \
  MICA_SERVING_TP_SIZE=1 MICA_ACT_PHYSICAL_GPUS=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
  PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
  "$PY" scripts/run_ca_rewind_loop.py --config "$CONFIG" --traj-dir "$TRAJ" \
   --swebench-only --max-rounds 3 --act-max-iterations 500 --rewind-temperature 1.0 \
   --output-dir "$OUT/generation" --rewind-output-dir "$OUT/rewind" --task-file "$TASKS" \
   --task-metadata "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
   --validation-protocol official_testspec_buildkit_v2 \
   --resume-compatible-validation-protocol official_instance_image_v1 \
   --exp-tag "${MODEL}-new-l3-${BACKEND}-terminal-fallback" --locator "$LOCATOR" \
   --method-contract "$METHOD" --mi-calibration "$CALIBRATION" --skill-min-similarity 0.28 \
   --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
   --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
   2>&1 | tee -a "$OUT/worker.log"
 set -e
 # Return after one sweep so the sequence supervisor can freeze an expanded
 # batch of newly graded failures. Retryable cases remain retryable on resume.
 break
done
