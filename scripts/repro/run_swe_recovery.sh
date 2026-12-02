#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
source scripts/repro/runtime_env.sh

dataset="${1:?usage: run_swe_recovery.sh DATASET METHOD RUN_ID TRAJ_DIR TASK_FILE TASK_METADATA SKILLS_DIR MEMORY_DIR}"
method="${2:?missing method}"
run_id="${3:?missing run id}"
traj_dir="${4:?missing trajectory directory}"
task_file="${5:?missing task file}"
task_metadata="${6:?missing public benchmark task metadata JSON}"
skills_dir="${7:?missing frozen same-dataset skills directory}"
memory_dir="${8:?missing frozen same-dataset memory directory}"
case "$dataset" in swe_lite|swe_verified) ;; *) printf 'SWE recovery supports swe_lite/swe_verified only\n' >&2; exit 2;; esac
case "$method" in
  formal_l1|analysis_direct_feedback_rewind|analysis_mi_feedback_rewind|analysis_memory_feedback_rewind) ;;
  formal_l2|formal_l3)
    printf '%s is not a post-failure recovery method; use run_formal_online_swe.sh\n' "$method" >&2
    exit 22
    ;;
  agenttracer|llm_judge|adamast)
    printf '%s is a no-feedback/no-rewind comparison and cannot use the recovery runner\n' "$method" >&2
    exit 21
    ;;
  *) printf 'unsupported recovery method: %s\n' "$method" >&2; exit 2;;
esac

export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$MICA_PYTHON" scripts/repro/preflight.py --profile generation --dataset "$dataset"
config="$MICA_RUNTIME_ROOT/config/${dataset}-${run_id}.yaml"
"$MICA_PYTHON" scripts/repro/render_mica_config.py --dataset "$dataset" --output "$config"
out="$MICA_OUTPUT_ROOT/$run_id/$dataset/$method/recovery"
mkdir -p "$out/generation" "$out/rewind"

flags=()
case "$method" in
  formal_l1)
    "$MICA_PYTHON" scripts/repro/skills_gate.py --dataset "$dataset" \
      --manifest "$(dirname "$skills_dir")/frozen_manifest.json"
    flags+=(--method-contract formal_l1 --locator multi_candidate_mi \
      --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills)
    ;;
  analysis_direct_feedback_rewind)
    flags+=(--method-contract analysis_direct_feedback_rewind \
      --locator direct_llm_v2 --no-mi --freeze-skills)
    ;;
  analysis_mi_feedback_rewind)
    flags+=(--method-contract analysis_mi_feedback_rewind \
      --locator direct_llm_v2 --freeze-skills)
    ;;
  analysis_memory_feedback_rewind)
    flags+=(--method-contract analysis_memory_feedback_rewind \
      --locator direct_llm_v2 --freeze-skills)
    ;;
esac

"$MICA_PYTHON" scripts/repro/experiment_preflight.py \
  --select "$task_file" --output-root "$out/generation" \
  --method "$method" --feedback-rewind

"$MICA_PYTHON" scripts/run_ca_rewind_loop.py \
  --config "$config" --traj-dir "$traj_dir" --task-file "$task_file" \
  --task-metadata "$task_metadata" \
  --skills-dir "$skills_dir" --memory-dir "$memory_dir" \
  --max-rounds 3 --act-max-iterations 500 --swebench-only \
  "${flags[@]}" \
  --output-dir "$out/generation" --rewind-output-dir "$out/rewind" \
  --resume-results "$out/generation/results.jsonl" \
  --exp-tag "$run_id-$dataset-$method"

printf 'Recovery complete; export and gate final predictions before evaluation: %s\n' "$out"
