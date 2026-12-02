#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
source scripts/repro/runtime_env.sh

dataset="${1:?usage: run_formal_online_swe.sh DATASET METHOD RUN_ID TASK_METADATA [TRAIN_ROOT]}"
method="${2:?missing method}"
run_id="${3:?missing run id}"
tasks="${4:?missing public benchmark task metadata JSON}"
train_root="${5:-${MICA_TRAIN_ROOT:-runtime/artifacts/training}}"

case "$dataset" in
  swe_lite)
    select="data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt"
    ;;
  swe_verified)
    select="data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt"
    ;;
  *) printf 'formal online SWE supports swe_lite/swe_verified only\n' >&2; exit 2 ;;
esac
case "$method" in
  formal_l2|formal_l3) ;;
  *) printf 'online runner accepts formal_l2 or formal_l3, not %s\n' "$method" >&2; exit 2 ;;
esac

export MICA_TRAIN_ROOT="$(resolve_repo_path "$train_root")"
export MICA_OFFLINE_BUILD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
config="$MICA_RUNTIME_ROOT/config/${dataset}-${run_id}.yaml"
"$MICA_PYTHON" scripts/repro/render_mica_config.py --dataset "$dataset" --output "$config"
out="$MICA_OUTPUT_ROOT/$run_id/$dataset/$method"

"$MICA_PYTHON" scripts/repro/experiment_preflight.py \
  --select "$select" --output-root "$out" --method "$method" \
  --gpus "${MICA_EXPECTED_GPUS:-}"

"$MICA_PYTHON" scripts/run_formal_mica_online_swe_20260826.py \
  --method "$method" --dataset "$dataset" --config "$config" \
  --select "$select" --tasks "$tasks" --output-dir "$out"

printf 'Generation complete; run the fixed external evaluator on %s/predictions.jsonl\n' "$out"
