#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917
COMPARISON=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
TRAINED=/root/data/mica_experiments/yingboyun_lite_skills_training/artifacts/gptoss20b/swe_lite
STACK="$BASE/runtime_stack"
CONFIG="$STACK/runtime/gptoss20b-swe-lite-formal.yaml"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
TASK_JSON="$COMPARISON/frozen/test_unresolved.json"
TRAJ_DIR="$COMPARISON/frozen/trajectories"
DIND_RUNTIME_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
PROTOCOL_REVISION=gptoss20b_new_l1_test150_official_unresolved_20260917_buildkit_v1
ARM=${1:-all}

SOCK="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
[[ -n "$SOCK" ]] || { printf '%s no DinD socket\n' "$(date -Is)"; exit 1; }
[[ -s "$CONFIG" ]] || { printf '%s missing rendered config: %s\n' "$(date -Is)" "$CONFIG"; exit 1; }

EXPECTED="$($PY_SYS - "$TASK_JSON" <<'PY'
import json, sys
values = json.load(open(sys.argv[1]))
assert len(values) == 106 and len(values) == len(set(values))
print(len(values))
PY
)"

mkdir -p "$BASE/runtime"
exec 9>"$BASE/runtime/new-l1-launcher.lock"
flock -w 20 9 || exit 0

log() { printf '%s %s\n' "$(date -Is)" "$*"; }

alive() {
  local pid_file=$1 pid
  [[ -s "$pid_file" ]] || return 1
  pid=$(<"$pid_file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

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
        task_id = str(row.get("task_id") or "")
        if task_id in targets: latest[task_id] = row
def valid(row):
    if row.get("ca_analysis_failed"): return False
    if str(row.get("final_failure_reason") or "").lower() == "infrastructure": return False
    if row.get("localization_result") and not row.get("localization_immutable_digest"):
        return False
    return not any(
        str(item.get("reflection_reason") or "").lower() == "infrastructure"
        for item in row.get("rounds") or [] if isinstance(item, dict)
    )
print(sum(valid(row) for row in latest.values()))
PY
}

start_arm() {
  local name=$1 contract=$2 locator=$3
  local dir="$BASE/$name" pid_file="$BASE/$name/worker.pid" completed
  alive "$pid_file" && return 0
  completed=$(valid_count "$dir/generation/results.jsonl" 2>/dev/null || printf 0)
  if (( completed >= EXPECTED )); then
    log "$name complete=$completed/$EXPECTED"
    return 0
  fi
  mkdir -p "$dir/generation" "$dir/rewind" "$dir/localization"
  cd "$CODE" || exit 1
  nohup env \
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
      --skills-dir "$TRAINED/skills" --memory-dir "$TRAINED/memory" --library "" \
      --locator "$locator" --method-contract "$contract" \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
      --swebench-only --max-rounds 3 --act-max-iterations 500 \
      --rewind-temperature 1.0 \
      --output-dir "$dir/generation" --rewind-output-dir "$dir/rewind" \
      --task-file "$TASK_JSON" --task-metadata "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --validation-protocol official_testspec_buildkit_v2 \
      --resume-compatible-validation-protocol official_instance_image_v1 \
      --exp-tag "gptoss20b-$name-test106" \
      >>"$dir/worker.log" 2>&1 </dev/null 8>&- 9>&- &
  printf '%s\n' "$!" >"$pid_file"
  log "started $name pid=$! resume=$completed/$EXPECTED locator=$locator"
}

case "$ARM" in
  l1_agentracer) start_arm l1_agentracer L1-AgentTracer tracerv2 ;;
  l1_llm_judge) start_arm l1_llm_judge L1-LLMJudge llm_judge ;;
  all)
    start_arm l1_agentracer L1-AgentTracer tracerv2
    start_arm l1_llm_judge L1-LLMJudge llm_judge
    ;;
  *) log "unknown arm: $ARM"; exit 2 ;;
esac
