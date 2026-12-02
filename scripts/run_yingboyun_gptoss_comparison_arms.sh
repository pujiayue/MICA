#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
SOCK=/var/ebcloud/ed05e508-50f0-410a-b38d-673ec8173635/dind/docker.sock
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
EMPTY_SKILLS="$CODE/data/skills_frozen/empty_zero_20260808"
TASK_JSON="$BASE/frozen/test_unresolved.json"
TASK_TXT="$BASE/frozen/test_unresolved.txt"
EXPECTED=106
ARM=${1:-all}

mkdir -p "$BASE/runtime"
exec 9>"$BASE/runtime/launcher-v2.lock"
flock -w 20 9 || exit 0

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

alive() {
  local pid_file=$1 pid
  [[ -s "$pid_file" ]] || return 1
  pid=$(<"$pid_file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

ca_completed() {
  local result_file=$1
  "$PY_SYS" - "$TASK_JSON" "$result_file" <<'PY'
import json
import sys
from pathlib import Path

tasks = set(json.loads(Path(sys.argv[1]).read_text()))
latest = {}
path = Path(sys.argv[2])
if path.is_file():
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id in tasks:
            latest[task_id] = row
done = 0
for task_id, row in latest.items():
    reason = str(row.get("final_failure_reason") or "").lower()
    if reason == "infrastructure" or row.get("ca_analysis_failed"):
        continue
    rounds = row.get("rounds") or []
    if any(str(item.get("reflection_reason") or "").lower() == "infrastructure" for item in rounds if isinstance(item, dict)):
        continue
    done += 1
print(done)
PY
}

ada_completed() {
  "$PY_SYS" - "$TASK_TXT" "$BASE/arms/adamast_inspired/generation/results.jsonl" "$BASE/arms/adamast_inspired/generation/predictions.jsonl" <<'PY'
import json
import sys
from pathlib import Path

tasks = {line.strip() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()}
valid_results = set()
results = Path(sys.argv[2])
if results.is_file():
    for line in results.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id in tasks and not row.get("error"):
            valid_results.add(task_id)
valid_predictions = set()
predictions = Path(sys.argv[3])
if predictions.is_file():
    for line in predictions.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("instance_id") or "")
        if task_id in valid_results and not row.get("generation_error"):
            valid_predictions.add(task_id)
print(len(valid_predictions))
PY
}

start_ca() {
  local name=$1 baseline=$2 config=$3 diagnosis=$4
  local dir="$BASE/arms/$name" pid_file="$BASE/arms/$name/formal-run.pid"
  local completed
  if [[ -f "$dir/HOLD" ]]; then
    log "$name held: $(<"$dir/HOLD")"
    return
  fi
  if alive "$pid_file"; then
    return
  fi
  completed=$(ca_completed "$dir/generation/results.jsonl" 2>/dev/null || printf '0')
  if [[ "$completed" -ge "$EXPECTED" ]]; then
    log "$name complete=$completed/$EXPECTED"
    return
  fi
  mkdir -p "$dir/generation" "$dir/rewind"
  cd "$CODE" || exit 1
  nohup env \
    DOCKER_HOST="unix://$SOCK" \
    DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" \
    MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 \
    MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 \
    "$PY" scripts/run_ca_rewind_loop.py \
      --config "$config" \
      --traj-dir "$BASE/frozen/trajectories" \
      --skills-dir "$EMPTY_SKILLS" \
      --library "$BASE/frozen/library.json" \
      --swebench-only --max-rounds 3 --act-max-iterations 500 \
      --feedback-baseline "$baseline" \
      --reuse-diagnoses-from "$diagnosis" \
      --no-rediagnose --rewind-temperature 1.0 \
      --output-dir "$dir/generation" \
      --rewind-output-dir "$dir/rewind" \
      --task-file "$TASK_JSON" \
      --validation-protocol official_instance_image_v1 \
      >>"$dir/formal-run.log" 2>&1 </dev/null 8>&- 9>&- &
  printf '%s\n' "$!" >"$pid_file"
  log "started $name pid=$! resume=$completed/$EXPECTED"
}

start_ada() {
  local dir="$BASE/arms/adamast_inspired" pid_file="$BASE/arms/adamast_inspired/formal-run.pid"
  local completed
  if [[ -f "$dir/HOLD" ]]; then
    log "adamast_inspired held: $(<"$dir/HOLD")"
    return
  fi
  if alive "$pid_file"; then
    return
  fi
  completed=$(ada_completed 2>/dev/null || printf '0')
  if [[ "$completed" -ge "$EXPECTED" ]]; then
    log "adamast_inspired complete=$completed/$EXPECTED"
    return
  fi
  mkdir -p "$dir/generation"
  cd "$CODE" || exit 1
  nohup env \
    DOCKER_HOST="unix://$SOCK" \
    DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" \
    MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 \
    MICA_BUILDKIT_ONLY=1 \
    MICA_BUILDKIT_VALIDATION=1 \
    MICA_FORMAL_IMAGE_WORKSPACE=1 \
    "$PY" experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py \
      --config scripts/gptoss_comparison_gpu1.yaml \
      --tasks-json integrations/openhands-benchmarks/swebench_lite_tasks_local.json \
      --test-ids "$TASK_TXT" \
      --forbidden-test-ids "$BASE/frozen/test150.txt" \
      --taxonomy "$dir/training/adaptive_taxonomy.json" \
      --output-dir "$dir/generation" \
      --benchmark swebench_lite \
      >>"$dir/formal-run.log" 2>&1 </dev/null 8>&- 9>&- &
  printf '%s\n' "$!" >"$pid_file"
  log "started adamast_inspired pid=$! resume=$completed/$EXPECTED"
}

case "$ARM" in
  agenttracer_v2)
    start_ca agenttracer_v2 agenttracer scripts/gptoss_comparison_gpu0.yaml "$BASE/frozen/diagnoses/agenttracer_v2.jsonl"
    ;;
  llm_as_judge)
    start_ca llm_as_judge llm_judge scripts/gptoss_comparison_gpu1.yaml "$BASE/frozen/diagnoses/llm_as_judge.jsonl"
    ;;
  adamast_inspired)
    start_ada
    ;;
  all)
    start_ca agenttracer_v2 agenttracer scripts/gptoss_comparison_gpu0.yaml "$BASE/frozen/diagnoses/agenttracer_v2.jsonl"
    start_ca llm_as_judge llm_judge scripts/gptoss_comparison_gpu1.yaml "$BASE/frozen/diagnoses/llm_as_judge.jsonl"
    start_ada
    ;;
  *)
    log "unknown arm: $ARM"
    exit 2
    ;;
esac
