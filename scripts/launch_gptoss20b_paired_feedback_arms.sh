#!/usr/bin/env bash
set -euo pipefail

# Matched-pair protocol: every arm consumes the exact same frozen pure-method
# localization and the same Act runtime. The treatment changes only the bounded
# redo feedback (locator-only versus locator + calibrated MI/frozen skills).

CODE=/root/MICA/code_ready
SOURCE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
BASE=/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915
TRAINED=/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite
STACK=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917/runtime_stack
CONFIG="$STACK/runtime/gptoss20b-swe-lite-formal.yaml"
CALIBRATION=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917/new_l2_calibration/frozen_multisignal_gate.json
AT_DIAG="$SOURCE/frozen/diagnoses/agenttracer_v2.jsonl"
JUDGE_DIAG="$SOURCE/frozen/diagnoses/llm_as_judge.jsonl"
TASK_JSON="$SOURCE/frozen/test_unresolved.json"
TRAJ_DIR="$SOURCE/frozen/trajectories"
TASK_META="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
DIND_RUNTIME_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
PROTOCOL_REVISION=gptoss20b_l1_paired_feedback_only_test106_20260915_v1
SKILL_MIN_SIMILARITY=0.28
ARM=${1:-status}

log() { printf '%s %s\n' "$(date -Is)" "$*"; }

for required in "$CONFIG" "$CALIBRATION" "$AT_DIAG" "$JUDGE_DIAG" \
                "$TASK_JSON" "$TASK_META"; do
  [[ -s "$required" ]] || { log "missing protocol input: $required"; exit 2; }
done

SOCK="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$SOCK" ]] || { log "missing DinD socket"; exit 2; }
mkdir -p "$BASE"

EXPECTED="$($PY_SYS - "$TASK_JSON" <<'PY'
import json, sys
values = json.load(open(sys.argv[1]))
assert len(values) == 106 and len(values) == len(set(values))
print(len(values))
PY
)"

write_manifest() {
  "$PY_SYS" - "$BASE/PAIRED_PROTOCOL.json" "$CONFIG" "$CALIBRATION" \
      "$AT_DIAG" "$JUDGE_DIAG" "$TASK_JSON" "$TASK_META" \
      "$SKILL_MIN_SIMILARITY" <<'PY'
import hashlib, json, pathlib, sys
out, *paths, threshold = sys.argv[1:]
def digest(path):
    value = pathlib.Path(path)
    return {"path": str(value), "sha256": hashlib.sha256(value.read_bytes()).hexdigest()}
payload = {
    "schema_version": 1,
    "protocol": "paired_localization_feedback_only_v1",
    "model": "GPTOSS-20B",
    "dataset": "SWE-Lite frozen test baseline-unresolved (106)",
    "act_generation": {
        "temperature": 1.0, "top_p": 0.95, "top_k": None,
        "max_iterations": 500, "max_rounds": 3,
        "condenser_max_size": 240, "serving_precision": "mxfp4",
    },
    "controlled_variables": [
        "task IDs", "source trajectories", "pure-method localization",
        "Act model checkpoint", "serving precision", "generation parameters",
        "replay/validation protocol",
    ],
    "only_treatment_difference": "redo_feedback",
    "act_feedback_policy": {
        "name": "calibrated_task_summary_v1", "target_chars": "1000-1900",
        "full_mi_and_skills_are_audit_only": True,
        "skill_min_similarity": float(threshold),
        "low_similarity_outcome": "no_skill_match",
    },
    "inputs": [digest(path) for path in paths],
}
pathlib.Path(out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
PY
}
write_manifest

valid_count() {
  "$PY_SYS" - "$TASK_JSON" "$1" <<'PY'
import json, sys
from pathlib import Path
targets = set(json.loads(Path(sys.argv[1]).read_text()))
latest = {}
path = Path(sys.argv[2])
if path.is_file():
    for line in path.read_text(errors="replace").splitlines():
        try: row = json.loads(line)
        except (json.JSONDecodeError, TypeError): continue
        if row.get("task_id") in targets: latest[row["task_id"]] = row
def valid(row):
    return (
        not row.get("ca_analysis_failed")
        and row.get("final_failure_reason") not in {
            "infrastructure", "empty_patch_retry_required"
        }
    )
print(sum(valid(row) for row in latest.values()))
PY
}

run_arm() {
  local name=$1 mode=$2 method=$3 ledger=$4 locator=$5
  local dir="$BASE/$name" completed
  mkdir -p "$dir/generation" "$dir/rewind"
  completed=$(valid_count "$dir/generation/results.jsonl")
  if (( completed >= EXPECTED )); then
    log "$name already complete=$completed/$EXPECTED"
    return 0
  fi
  local method_args=()
  if [[ "$mode" == control ]]; then
    method_args=(
      --feedback-baseline "$method"
      --reuse-diagnoses-from "$ledger"
      --no-rediagnose
    )
  else
    method_args=(
      --locator "$locator"
      --method-contract "$method"
      --reuse-localizations-from "$ledger"
      --mi-calibration "$CALIBRATION"
      --skill-min-similarity "$SKILL_MIN_SIMILARITY"
      --skills-dir "$TRAINED/skills"
      --memory-dir "$TRAINED/memory"
      --library ""
      --skill-retrieval-top-k 3
      --require-faiss-skills
      --freeze-skills
    )
  fi
  log "starting $name resume=$completed/$EXPECTED"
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
      --output-dir "$dir/generation" --rewind-output-dir "$dir/rewind" \
      --task-file "$TASK_JSON" --task-metadata "$TASK_META" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "gptoss20b-$name-test106" \
      "${method_args[@]}" 2>&1 | tee -a "$dir/worker.log"
  completed=$(valid_count "$dir/generation/results.jsonl")
  (( completed >= EXPECTED )) || {
    log "$name stopped incomplete=$completed/$EXPECTED; sequence fails closed"
    return 1
  }
  log "$name complete=$completed/$EXPECTED"
}

status() {
  local name
  for name in control_agentracer l1_agentracer control_llmjudge l1_llmjudge; do
    log "$name $(valid_count "$BASE/$name/generation/results.jsonl")/$EXPECTED"
  done
  log "protocol manifest: $BASE/PAIRED_PROTOCOL.json"
}

validate_localizations() {
  local contract ledger locator
  cd "$CODE"
  for spec in \
      "L1-AgentTracer|$AT_DIAG|tracerv2" \
      "L1-LLMJudge|$JUDGE_DIAG|llm_judge"; do
    IFS='|' read -r contract ledger locator <<<"$spec"
    "$PY" scripts/run_ca_rewind_loop.py \
      --config "$CONFIG" --traj-dir "$TRAJ_DIR" --dry-run \
      --task-file "$TASK_JSON" --task-metadata "$TASK_META" \
      --locator "$locator" --method-contract "$contract" \
      --reuse-localizations-from "$ledger" \
      --validate-localization-cache-only \
      --mi-calibration "$CALIBRATION" \
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      --swebench-only --max-rounds 3 --act-max-iterations 500 \
      --rewind-temperature 1.0
  done
  log "both 106-case pure-method localization ledgers validated"
}

case "$ARM" in
  control_agentracer)
    run_arm control_agentracer control agenttracer "$AT_DIAG" tracerv2 ;;
  l1_agentracer)
    run_arm l1_agentracer treatment L1-AgentTracer "$AT_DIAG" tracerv2 ;;
  control_llmjudge)
    run_arm control_llmjudge control llm_judge "$JUDGE_DIAG" llm_judge ;;
  l1_llmjudge)
    run_arm l1_llmjudge treatment L1-LLMJudge "$JUDGE_DIAG" llm_judge ;;
  validate) validate_localizations ;;
  sequence)
    run_arm control_agentracer control agenttracer "$AT_DIAG" tracerv2
    run_arm l1_agentracer treatment L1-AgentTracer "$AT_DIAG" tracerv2
    run_arm control_llmjudge control llm_judge "$JUDGE_DIAG" llm_judge
    run_arm l1_llmjudge treatment L1-LLMJudge "$JUDGE_DIAG" llm_judge ;;
  status) status ;;
  *) log "usage: $0 {status|validate|sequence|control_agentracer|l1_agentracer|control_llmjudge|l1_llmjudge}"; exit 2 ;;
esac
