#!/usr/bin/env bash
# Canonical Act/base generation entry point.  Recovery methods consume its
# gated output according to docs/REPRODUCIBILITY.md.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
source scripts/repro/runtime_env.sh

dataset="${1:?usage: run_offline.sh DATASET RUN_ID [WORKERS]}"
run_id="${2:?usage: run_offline.sh DATASET RUN_ID [WORKERS]}"
workers="${3:-1}"
case "$dataset" in
  swe_lite)
    source_name=princeton-nlp/SWE-bench_Lite
    select=data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt
    module=benchmarks.swebench.run_infer
    ;;
  swe_verified)
    source_name=princeton-nlp/SWE-bench_Verified
    select=data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt
    module=benchmarks.swebench.run_infer
    ;;
  gaia)
    source_name=gaia-benchmark/GAIA
    select=data/splits/gaia_protocol_20260826/gaia_test35.txt
    module=benchmarks.gaia.run_infer
    ;;
  *) printf 'dataset is not in the paper allowlist: %s\n' "$dataset" >&2; exit 2 ;;
esac

export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENHANDS_BUILDKIT_CACHE_MODE=off OPENHANDS_SUPPRESS_BANNER=1
"$MICA_PYTHON" scripts/repro/preflight.py --profile generation --dataset "$dataset"
llm_config="$MICA_RUNTIME_ROOT/config/llm.json"
"$MICA_PYTHON" scripts/repro/render_llm_config.py --output "$llm_config"
run_root="$MICA_OUTPUT_ROOT/$run_id/$dataset/base"
generation="$run_root/generation"
mkdir -p "$generation" "$run_root/gate"
"$MICA_PYTHON" scripts/repro/experiment_preflight.py \
  --select "$select" --output-root "$generation" --method base

common=("$llm_config" --workspace docker --num-workers "$workers" --n-critic-runs 1 \
  --max-retries 0 --select "$REPO_ROOT/$select" --output-dir "$generation" \
  --note "$run_id" --max-iterations 500)
if [[ "$dataset" == gaia ]]; then
  extra=(--dataset "$source_name" --level 2023_all --split validation --critic pass)
else
  extra=(--dataset "$source_name" --split test --critic finish_with_production_patch)
fi
(
  cd integrations/openhands-benchmarks
  "$MICA_PYTHON" "$REPO_ROOT/scripts/repro/retry_command.py" \
    --state "$run_root/generation.retry-state.json" --attempts 5 --base-cooldown 60 -- \
    .venv/bin/python -m "$module" "${common[@]}" "${extra[@]}"
)

"$MICA_PYTHON" scripts/repro/generation_gate.py \
  --select "$select" --input-glob "$generation/**/output*.jsonl" \
  --ready "$run_root/gate/ready_for_eval.jsonl" \
  --retry "$run_root/gate/retry.jsonl" \
  --quarantine "$run_root/gate/quarantine.jsonl" \
  --summary "$run_root/gate/generation_manifest.json"
printf 'Generation is evaluator-ready: %s\n' "$run_root/gate/ready_for_eval.jsonl"
