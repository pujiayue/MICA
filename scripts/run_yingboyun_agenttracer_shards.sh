#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
ARM="$BASE/arms/agenttracer_v2"
ROOT="$ARM/parallel_2gpu_20260901"
SOCK=/var/ebcloud/ed05e508-50f0-410a-b38d-673ec8173635/dind/docker.sock
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
RECORDS=/root/data/swebench_lite_official_images/.agent_prebuild_oci/records
EMPTY_SKILLS="$CODE/data/skills_frozen/empty_zero_20260808"
DIAGNOSES="$BASE/frozen/diagnoses/agenttracer_v2.jsonl"

[[ -f "$ROOT/ENABLED" ]] || exit 0
mkdir -p "$ROOT"
exec 7>"$ROOT/launcher.lock"
flock -w 10 7 || exit 0

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

alive() {
  local file=$1 pid
  [[ -s "$file" ]] || return 1
  pid=$(<"$file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

completed() {
  "$PY_SYS" - "$1" "$2" <<'PY'
import json,sys
from pathlib import Path
tasks=set(json.loads(Path(sys.argv[1]).read_text()))
latest={}
p=Path(sys.argv[2])
if p.is_file():
    for line in p.read_text(errors="replace").splitlines():
        try: row=json.loads(line)
        except (json.JSONDecodeError,TypeError): continue
        task_id=str(row.get("task_id") or "")
        if task_id in tasks: latest[task_id]=row
done=0
for row in latest.values():
    if row.get("ca_analysis_failed"): continue
    if str(row.get("final_failure_reason") or "").lower()=="infrastructure": continue
    rounds=row.get("rounds") or []
    if any(str(x.get("reflection_reason") or "").lower()=="infrastructure" for x in rounds if isinstance(x,dict)): continue
    done += 1
print(done)
PY
}

expected() {
  "$PY_SYS" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$1"
}

start_shard() {
  local shard=$1 gpu=$2 port=$3 dir tasks pid_file done total
  dir="$ROOT/$shard"
  tasks="$ROOT/${shard}_tasks.json"
  pid_file="$dir/runner.pid"
  [[ -f "$tasks" ]] || return 0
  if alive "$pid_file"; then return 0; fi
  done=$(completed "$tasks" "$dir/generation/results.jsonl" 2>/dev/null || printf '0')
  total=$(expected "$tasks")
  if [[ "$done" -ge "$total" ]]; then
    log "$shard complete=$done/$total"
    return 0
  fi
  mkdir -p "$dir/generation" "$dir/rewind"
  cd "$CODE" || exit 1
  nohup env \
    DOCKER_HOST="unix://$SOCK" DOCKER_API_VERSION=1.45 \
    MICA_AGENT_OCI_RECORD_ROOT="$RECORDS" \
    MICA_AUTO_RESTORE_AGENT_IMAGE=1 \
    MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 \
    MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1 \
    "$PY" scripts/run_ca_rewind_loop.py \
      --config "scripts/gptoss_comparison_gpu${gpu}.yaml" \
      --traj-dir "$BASE/frozen/trajectories" \
      --skills-dir "$EMPTY_SKILLS" \
      --library "$BASE/frozen/library.json" \
      --swebench-only --max-rounds 3 --act-max-iterations 500 \
      --feedback-baseline agenttracer \
      --reuse-diagnoses-from "$DIAGNOSES" \
      --no-rediagnose --rewind-temperature 1.0 \
      --output-dir "$dir/generation" \
      --rewind-output-dir "$dir/rewind" \
      --task-file "$tasks" \
      --validation-protocol official_instance_image_v1 \
      >>"$dir/runner.log" 2>&1 </dev/null 7>&- 8>&- 9>&- &
  printf '%s\n' "$!" >"$pid_file"
  log "started $shard gpu=$gpu port=$port pid=$! resume=$done/$total"
}

merge_results() {
  "$PY_SYS" "$CODE/scripts/merge_yingboyun_agenttracer_shards.py" \
    --task-order "$BASE/frozen/test_unresolved.json" \
    --main-results "$ARM/generation/results.jsonl" \
    --shard-results "$ROOT/gpu0/generation/results.jsonl" \
    --shard-results "$ROOT/gpu1/generation/results.jsonl"
}

merge_results 2>/dev/null || true
start_shard gpu0 0 8010
start_shard gpu1 1 8011
merge_results 2>/dev/null || true

d0=$(completed "$ROOT/gpu0_tasks.json" "$ROOT/gpu0/generation/results.jsonl" 2>/dev/null || printf '0')
d1=$(completed "$ROOT/gpu1_tasks.json" "$ROOT/gpu1/generation/results.jsonl" 2>/dev/null || printf '0')
t0=$(expected "$ROOT/gpu0_tasks.json")
t1=$(expected "$ROOT/gpu1_tasks.json")
if [[ "$d0" -ge "$t0" && "$d1" -ge "$t1" ]]; then
  merge_results
  printf '%s\n' "$(date -Is)" >"$ROOT/COMPLETE"
  log "all AgentTracer shards complete gpu0=$d0/$t0 gpu1=$d1/$t1"
fi
