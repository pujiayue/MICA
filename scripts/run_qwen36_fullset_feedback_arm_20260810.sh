#!/usr/bin/env bash
set -uo pipefail

METHOD="${1:?agenttracer, llm_judge, mica_l1, mica_l2, or mica_l3}"
MODEL_KEY="${2:-qwen36_35b_a3b}"
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PROTOCOL="$PROJECT/data/splits/fullset_method_protocol_20260810"
case "$MODEL_KEY:$METHOD" in
  qwen36_35b_a3b:agenttracer|qwen36_35b_a3b:llm_judge)
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8014_official_unresolved.yaml"
    LLM_CONFIG=".llm_config/qwen36_fullset_gpu45.json"
    ;;
  qwen36_35b_a3b:mica_l1|qwen36_35b_a3b:mica_l2|qwen36_35b_a3b:mica_l3)
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
    LLM_CONFIG=".llm_config/qwen36_fullset_gpu01.json"
    ;;
  qwen35_9b:agenttracer|qwen35_9b:mica_l1|qwen35_9b:mica_l3)
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen35_remote_gpu0.yaml"
    LLM_CONFIG=".llm_config/qwen35_9b_remote_gpu0.json"
    ;;
  qwen35_9b:llm_judge|qwen35_9b:mica_l2)
    CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen35_remote_gpu1.yaml"
    LLM_CONFIG=".llm_config/qwen35_9b_remote_gpu1.json"
    ;;
  *) exit 2 ;;
esac
OUT="/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810/${MODEL_KEY}/${METHOD}"
if [[ "$MODEL_KEY" == qwen35_9b ]]; then RUN_TAG=qwen35; else RUN_TAG=qwen36; fi
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
TRAINED="/new_disk1/jiayue_pu_data/mica_skills_training_fullset_20260810/qwen36_swegym_train299"
PY="$BENCH/.venv/bin/python"

export DOCKER_HOST="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"
export XDG_RUNTIME_DIR="${MICA_DATASET_XDG_RUNTIME_DIR:-/tmp/xdg-run-1016-datasets}"
export OPENHANDS_IMAGE_BUILD_LOCK="/tmp/openhands-image-build-old-daemon.lock"
export OPENHANDS_BUILDKIT_CACHE_MODE="off"
export XDG_CACHE_HOME="/new_disk1/jiayue_pu_data/user_cache/xdg"
export HF_HOME="/new_disk1/jiayue_pu_data/user_cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python-bytecode"
export NO_PROXY="localhost,127.0.0.1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENHANDS_SUPPRESS_BANNER=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$OUT/logs"
# The dataset Docker data root currently shares an ext4 journal with all
# experiment outputs.  More than one container per arm caused agent-server
# startup to block in jbd2/lock_rename and reduced GPU throughput to zero.
# Default to one container per arm; operators may raise this after storage is
# moved to an independent filesystem and measured healthy.
GENERATION_WORKERS="${QWEN36_GENERATION_WORKERS:-1}"

archive_generation_errors() {
  local run_root="$1" audit_root="$2"
  local stamp
  stamp="$(date +%Y%m%dT%H%M%S)"
  mkdir -p "$audit_root"
  while IFS= read -r -d '' run_dir; do
    local errors="$run_dir/output_errors.jsonl"
    if [[ -s "$errors" ]]; then
      # Source and audit directory share a filesystem.  Rename instead of
      # copying so recovery does not amplify I/O on the Docker data disk.
      mv "$errors" "$audit_root/output_errors.${stamp}.$(basename "$run_dir").jsonl"
      : >"$errors"
    fi
    local attempt temporary
    for attempt in "$run_dir"/output.critic_attempt_*.jsonl; do
      [[ -f "$attempt" ]] || continue
      # Emergency low-I/O mode runs Docker writable layers on /dev/sda while
      # results remain on newdisk1. Do not rewrite large attempt journals while
      # the newdisk1 ext4 journal is recovering.
      [[ "${MICA_LOW_IO_MODE:-0}" == 1 ]] && continue
      # Avoid rewriting clean journals on every supervisor restart.  Those
      # redundant fsyncs can starve the Docker/WebSocket control path.
      jq -e 'select(.error != null)' "$attempt" >/dev/null 2>&1 || continue
      temporary="${attempt}.retry_filter.tmp"
      jq -c 'select(.error == null)' "$attempt" >"$temporary" \
        && mv "$temporary" "$attempt"
    done
  done < <(find "$run_root" -type d -name "*${RUN_TAG}_*_fresh_fullset*" -print0 2>/dev/null)
}

build_remaining() {
  "$PY" - "$1" "$2" <<'PY'
import json,pathlib,sys
select,out=map(pathlib.Path,sys.argv[1:])
done=set()
if out.exists():
 for p in list(out.rglob('output.jsonl')) + list(out.rglob('output.critic_attempt_*.jsonl')):
  for line in p.read_text(errors='replace').splitlines():
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   if r.get('error'):continue
   v=r.get('instance_id') or r.get('id')
   if v:done.add(str(v))
ids=[x.strip() for x in select.read_text().splitlines() if x.strip()]
remaining=[x for x in ids if x not in done]
path=out.parent/'remaining.txt'; path.parent.mkdir(parents=True,exist_ok=True)
path.write_text('\n'.join(remaining)+('\n' if remaining else ''))
print(len(remaining),path)
PY
}

binary_count() {
  "$PY" - "$1" <<'PY'
import json,pathlib,sys
c=0
for p in pathlib.Path(sys.argv[1]).glob('*/status.json'):
 try:s=json.loads(p.read_text()).get('status')
 except:continue
 c+=s in {'resolved','unresolved'}
print(c)
PY
}

run_dataset() {
  local short="$1" dataset="$2" expected="$3" select="$4" tasks="$5"
  local arm="$OUT/$short"
  local initial="$arm/initial" initial_eval="$arm/initial_eval"
  local recovery="$arm/recovery" recovery_eval="$arm/recovery_eval"
  mkdir -p "$initial" "$initial_eval" "$recovery/generation" "$recovery/rewind" "$recovery/memory"

  if ! pgrep -af "incremental_eval_completed_cases.py.*--eval-root $initial_eval" >/dev/null; then
    nohup env SWE_EVAL_DOCKER_HOST="$DOCKER_HOST" SWE_EVAL_XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
      python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
        --dataset "$dataset" --split test --timeout 1800 --poll-seconds 30 \
        --generation-root "$initial" --eval-root "$initial_eval" --select "$select" \
        --run-id-prefix "${RUN_TAG}_${METHOD}_${short}_fresh" \
        >"$arm/initial_eval.log" 2>&1 </dev/null &
  fi

  while true; do
    archive_generation_errors "$initial" "$arm/audit/retryable_generation_errors"
    read -r remaining remaining_file < <(build_remaining "$select" "$initial")
    [[ "$remaining" == 0 ]] && break
    (
      cd "$BENCH"
      "$PY" -m benchmarks.swebench.run_infer "$LLM_CONFIG" \
        --workspace docker --num-workers "$GENERATION_WORKERS" \
        --n-critic-runs 1 --max-retries 0 \
        --select "$remaining_file" --output-dir "$initial" \
        --note "${RUN_TAG}_${METHOD}_${short}_fresh_fullset" --dataset "$dataset" \
        --split test --max-iterations 500 --critic finish_with_production_patch
    ) >>"$arm/initial_generation.log" 2>&1 || true
    sleep 30
  done
  while [[ "$(binary_count "$initial_eval")" != "$expected" ]]; do sleep 60; done

  "$PY" - "$initial_eval" "$arm/unresolved.json" <<'PY'
import json,pathlib,sys
root,out=map(pathlib.Path,sys.argv[1:]); ids=[]
for p in root.glob('*/status.json'):
 r=json.loads(p.read_text())
 if r.get('status')=='unresolved':ids.append(str(r['instance_id']))
out.write_text(json.dumps(sorted(ids),indent=2)+'\n')
PY
  "$PY" "$ROOT/openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py" \
    --eval-root "$initial_eval" --tasks "$tasks" --out-dir "$arm/trajectories" \
    --task-file "$arm/unresolved.json" --ids-file "$arm/unresolved.json"

  nohup env DOCKER_HOST="$DOCKER_HOST" XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
    "$PY" -u "$PROJECT/scripts/follow_swebench_official_predictions.py" \
      --rewind-results "$recovery/generation/results.jsonl" --select "$arm/unresolved.json" \
      --dataset "$dataset" --eval-root "$recovery_eval" \
      --run-id-prefix "${RUN_TAG}_${METHOD}_${short}_recovery" --poll-seconds 30 \
      >"$arm/recovery_eval.log" 2>&1 </dev/null &
  recovery_flags=()
  recovery_skills="$ZERO"
  recovery_memory="$recovery/memory"
  if [[ "$METHOD" == agenttracer || "$METHOD" == llm_judge ]]; then
    recovery_flags+=(--feedback-baseline "$METHOD")
  elif [[ "$METHOD" == mica_l1 ]]; then
    recovery_flags+=(--freeze-skills --no-mi)
  elif [[ "$METHOD" == mica_l2 ]]; then
    recovery_flags+=(--freeze-skills)
  else
    [[ -f "$TRAINED/frozen_manifest.json" ]] || {
      printf 'MICA L3 requires frozen supervised skills: %s\n' \
        "$TRAINED/frozen_manifest.json" >&2
      return 4
    }
    recovery_skills="$TRAINED/skills"
    recovery_memory="$TRAINED/memory"
    recovery_flags+=(--freeze-skills)
  fi
  "$PY" -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$arm/trajectories" --task-file "$arm/unresolved.json" \
    --skills-dir "$recovery_skills" --memory-dir "$recovery_memory" \
    --library "$ZERO/library.json" --locator tracerv2 \
    --max-rounds 3 --act-max-iterations 500 --swebench-only \
    "${recovery_flags[@]}" --output-dir "$recovery/generation" \
    --rewind-output-dir "$recovery/rewind" --resume-results "$recovery/generation/results.jsonl" \
    --exp-tag "${RUN_TAG}_${METHOD}_${short}_fullset_recovery" \
    >"$arm/recovery_generation.log" 2>&1
  local unresolved
  unresolved=$(jq 'length' "$arm/unresolved.json")
  while [[ "$(binary_count "$recovery_eval")" != "$unresolved" ]]; do sleep 60; done
  "$PY" "$PROJECT/scripts/merge_fullset_method_statuses_20260810.py" \
    --select "$select" --initial-eval "$initial_eval" --recovery-eval "$recovery_eval" \
    --output "$arm/official/status.jsonl"
}

run_dataset swe_verified princeton-nlp/SWE-bench_Verified 500 \
  "$PROTOCOL/swe_verified_full500.txt" "$PROJECT/data/swebench_verified_tasks.json"
run_dataset swe_lite princeton-nlp/SWE-bench_Lite 300 \
  "$PROTOCOL/swe_lite_full300.txt" "$PROJECT/data/swebench_lite_tasks.json"
touch "$OUT/.swe_complete"
