#!/usr/bin/env bash
set -euo pipefail

LANE="${1:?usage: $0 0-or-1}"
[[ "$LANE" == 0 || "$LANE" == 1 ]] || { echo "lane must be 0 or 1" >&2; exit 2; }

CODE=/root/MICA/code_ready
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
BASE=/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915
TRAINED=/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite
STACK=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917/runtime_stack
CONFIG="$STACK/runtime/gptoss20b-swe-lite-formal.yaml"
CALIBRATION=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917/new_l2_calibration/frozen_multisignal_gate.json
AT_DIAG="$SOURCE/frozen/diagnoses/agenttracer_v2.jsonl"
TASK_JSON="$BASE/l1_agentracer_empty_patch_retry/attempt1/task_lane${LANE}.json"
TRAJ_DIR="$SOURCE/frozen/trajectories"
TASK_META="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
DIR="$BASE/l1_agentracer_empty_patch_retry/attempt1/lane${LANE}"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DIND_RUNTIME_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
PROTOCOL_REVISION=gptoss20b_l1_paired_feedback_empty_patch_retry_20260915_v1
SKILL_MIN_SIMILARITY=0.28

mkdir -p "$DIR/generation" "$DIR/rewind"
exec 9>"$DIR/lane.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$DIR/launcher.pid"

cleanup() { rm -f "$DIR/launcher.pid"; }
trap 'cleanup; exit 0' TERM INT
trap cleanup EXIT

for required in "$CONFIG" "$CALIBRATION" "$AT_DIAG" "$TASK_JSON" "$TASK_META"; do
  [[ -s "$required" ]] || { echo "missing protocol input: $required" >&2; exit 2; }
done

EXPECTED="$($PY_SYS - "$TASK_JSON" <<'PY'
import json, sys
values = json.load(open(sys.argv[1]))
assert values and len(values) == len(set(values))
print(len(values))
PY
)"

valid_count() {
  "$PY_SYS" - "$TASK_JSON" "$DIR/generation/results.jsonl" <<'PY'
import json, sys
from pathlib import Path
targets = set(json.loads(Path(sys.argv[1]).read_text()))
latest = {}
path = Path(sys.argv[2])
if path.is_file():
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if row.get("task_id") in targets:
            latest[row["task_id"]] = row
print(sum(
    not row.get("ca_analysis_failed")
    and row.get("final_failure_reason") not in {
        "infrastructure", "empty_patch_retry_required"
    }
    for row in latest.values()
))
PY
}

SOCK="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$SOCK" ]] || { echo "missing DinD socket" >&2; exit 2; }

while true; do
  before="$(valid_count)"
  if (( before >= EXPECTED )); then
    echo "$(date -Is) lane${LANE} complete=$before/$EXPECTED"
    exit 0
  fi
  echo "$(date -Is) lane${LANE} starting/resuming=$before/$EXPECTED"

  set +e
  cd "$CODE"
  env \
    DOCKER_HOST="unix://$SOCK" DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_DIRECT_OCI_TESTBED=1 \
    MICA_DIND_RUNTIME_LOCK="$DIND_RUNTIME_LOCK" \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1 \
    MICA_PROTOCOL_REVISION="$PROTOCOL_REVISION" \
    MICA_PARALLEL_MI_PROBES=1 MICA_DOCKER_WORKSPACE_ATTEMPTS=6 \
    MICA_DIND_READY_TIMEOUT=300 MICA_SERVING_PRECISION=mxfp4 \
    MICA_SERVING_TP_SIZE=1 MICA_ACT_PHYSICAL_GPUS=0 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_NO_INDEX=1 UV_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=true \
    PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat \
    "$PY" scripts/run_ca_rewind_loop.py \
      --config "$CONFIG" --traj-dir "$TRAJ_DIR" \
      --swebench-only --max-rounds 3 --act-max-iterations 500 \
      --rewind-temperature 1.0 \
      --output-dir "$DIR/generation" --rewind-output-dir "$DIR/rewind" \
      --task-file "$TASK_JSON" --task-metadata "$TASK_META" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "gptoss20b-l1_agentracer-empty-retry1-lane${LANE}" \
      --locator tracerv2 --method-contract L1-AgentTracer \
      --reuse-localizations-from "$AT_DIAG" \
      --mi-calibration "$CALIBRATION" \
      --skill-min-similarity "$SKILL_MIN_SIMILARITY" \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" \
      --library "" --skill-retrieval-top-k 3 \
      --require-faiss-skills --freeze-skills \
      2>&1 | tee -a "$DIR/worker.log"
  runner_rc="${PIPESTATUS[0]}"
  set -e

  after="$(valid_count)"
  echo "$(date -Is) lane${LANE} runner_rc=$runner_rc valid=$after/$EXPECTED"
  (( after >= EXPECTED )) && exit 0
  sleep 15
done
