#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PY="$BENCH/.venv/bin/python"
PROTOCOL="$PROJECT/data/splits/mica_skills_training_20260810"
TRAJ="$PROJECT/experiments/final_3layer/data/trajectories/diverse_train"
TASKS="$PROTOCOL/swegym_train_valid_failures_299.json"
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
OUT="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-swegym/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-swegym"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENHANDS_SUPPRESS_BANNER=1
export SWEGYM_METADATA_PARQUET="/new_disk4/jiayue_pu/data_disk1/datasets/SWE-Gym/SWE-Gym/data/train-00000-of-00001.parquet"
export MICA_REPO_CACHE="/new_disk1/jiayue_pu_data/mica_runtime_cache/swebench_repos"
export MICA_PHASE_LOG_DIR="/new_disk1/jiayue_pu_data/mica_runtime_cache/logs/phase_e35"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

mkdir -p "$OUT/skills" "$OUT/memory" "$OUT/generation" "$OUT/rewind" "$OUT/logs"

# Recovery verdicts are valid only in the official per-instance SWE-Gym
# environment.  Prefetch from the reachable DaoCloud DockerHub mirror and
# retain canonical xingyaoww tags.  This runs concurrently with generation;
# a not-yet-present image makes that case infrastructure-retryable.
if ! pgrep -af '[p]refetch_swegym_training_images_20260813.sh' >/dev/null; then
  nohup bash "$PROJECT/scripts/prefetch_swegym_training_images_20260813.sh" \
    >>"$OUT/logs/image_prefetch.log" 2>&1 </dev/null &
fi

# A semantic failure is a final supervised training outcome; an
# infrastructure failure is not.  Repeat resumably until all 299 cases have a
# non-infrastructure outcome.  The runner skips completed semantic rows and
# puts only infrastructure-invalid rows back into the queue.
while true; do
  "$PY" -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
    --skills-dir "$OUT/skills" --memory-dir "$OUT/memory" \
    --library "$ZERO/library.json" --locator tracerv2 --training-mode \
    --max-rounds 3 --act-max-iterations 500 \
    --exp-tag qwen36_swegym_train299_transactional_v3 \
    --output-dir "$OUT/generation" --rewind-output-dir "$OUT/rewind" \
    --resume-results "$OUT/generation/results.jsonl" \
    >>"$OUT/logs/training.log" 2>&1 || true
  pending=$("$PY" - "$OUT/generation/results.jsonl" "$TASKS" <<'PY'
import json,pathlib,sys
results,tasks=map(pathlib.Path,sys.argv[1:])
requested=set(json.loads(tasks.read_text()))
latest={}
if results.exists():
 for line in results.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r.get('task_id'):latest[str(r['task_id'])]=r
complete={task_id for task_id,row in latest.items()
          if not row.get('ca_analysis_failed')
          and row.get('validation_protocol')=='official_instance_image_v1'
          and row.get('final_failure_reason')!='infrastructure'
          and not any(round_row.get('reflection_reason')=='infrastructure'
                      for round_row in row.get('rounds',[]) if isinstance(round_row,dict))}
print(len(requested-complete))
PY
  )
  printf '[%s] supervised_training_pending=%s/299\n' "$(date -Is)" "$pending" \
    >>"$OUT/logs/training.log"
  [[ "$pending" == 0 ]] && break
  sleep 60
done

"$PY" - "$OUT" <<'PY'
import hashlib,json,pathlib,sys
from datetime import datetime,timezone
root=pathlib.Path(sys.argv[1]); latest={}
results=root/'generation/results.jsonl'
if results.exists():
 for line in results.read_text(errors='replace').splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r.get('task_id'):latest[str(r['task_id'])]=r
skills=sorted((root/'skills').glob('*/skill.json'))
payload=b''.join(p.read_bytes() for p in skills)
manifest={
 'schema_version':3,
 'protocol':'supervised-transactional-mica-swegym-train-v4-official-images',
 'created_at':datetime.now(timezone.utc).isoformat(),
 'expected_cases':299,
 'recorded_cases':len(latest),
 'recovered_cases':sum(bool(r.get('final_success')) for r in latest.values()),
 'infrastructure_retry_rows':sum(r.get('final_failure_reason')=='infrastructure' for r in latest.values()),
 'analysis_skill_count':sum(p.parent.name!='skill_feedback_summary' for p in skills),
 'feedback_summary_skill_count':sum(p.parent.name=='skill_feedback_summary' for p in skills),
 'skill_sha256':hashlib.sha256(payload).hexdigest(),
 'max_recovery_rounds':3,
 'act_max_iterations_per_round':500,
 'commit_rule':'NOPE/UPDATE/ADD, feedback summary, and memory persist only after verified recovery',
 'validation_protocol':'official_instance_image_v1',
}
(root/'frozen_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
PY

# AdaMAST uses the same zero-overlap supervised failures, but freezes a
# taxonomy rather than MICA skills.  Its exclusion hash covers the complete
# Verified-500 + Lite-300 test union so either full-set arm can verify leakage.
mkdir -p "$OUT/taxonomy"
"$PY" - "$PROJECT/data/splits/fullset_method_protocol_20260810" \
  "$OUT/taxonomy/swe_full800_forbidden.txt" <<'PY'
import pathlib
import sys

protocol, output = map(pathlib.Path, sys.argv[1:])
ids = []
for name in ("swe_verified_full500.txt", "swe_lite_full300.txt"):
    ids.extend(line.strip() for line in (protocol / name).read_text().splitlines())
ids = sorted(set(filter(None, ids)))
if len(ids) != 800:
    raise SystemExit(f"expected 800 unique SWE held-out IDs, found {len(ids)}")
output.write_text("\n".join(ids) + "\n")
PY

if [[ ! -s "$OUT/taxonomy/adaptive_taxonomy.json" ]]; then
  "$PY" "$PROJECT/experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --train-ids "$TASKS" \
    --forbidden-test-ids "$OUT/taxonomy/swe_full800_forbidden.txt" \
    --output "$OUT/taxonomy/adaptive_taxonomy.json" \
    --expected-traces 299 --batch-size 5 --max-codes 12 \
    >>"$OUT/logs/taxonomy_training.log" 2>&1
fi
