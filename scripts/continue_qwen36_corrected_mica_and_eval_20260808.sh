#!/usr/bin/env bash
set -uo pipefail

# Continue the corrected zero-skill protocol after the three Lite arms finish:
# Verified-Mini L1/L2/L3 generation, followed by official evaluation of both
# SWE datasets.  This keeps GPU generation ahead of Docker evaluation I/O.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_corrected_zero_skills_20260808"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
TRAIN_SKILLS="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest/training/verified_train50/skills"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$OUT/logs"

# Do not compete with the already-running corrected Lite matrix.
while pgrep -af 'run_ca_rewind_loop.py.*mica_qwen36_corrected_zero_skills_20260808/arms/lite/' >/dev/null; do
  sleep 60
done

TASKS="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
run_verified() {
  local method="$1" skills="$2"
  shift 2
  local arm="$OUT/arms/verified_mini/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  "$PY" "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
    --skills-dir "$skills" --memory-dir "$arm/memory" \
    --library "$ZERO/library.json" --locator direct_llm_v2 --max-rounds 3 \
    --act-max-iterations 500 --swebench-only --freeze-skills \
    --exp-tag "verified_mini_${method}_corrected_20260808" \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --resume-results "$arm/generation/results.jsonl" "$@" \
    >"$OUT/logs/verified_${method}.log" 2>&1
}

run_verified mica_l1 "$ZERO" --no-mi & p1=$!
run_verified mica_l2 "$ZERO" & p2=$!
run_verified mica_l3 "$TRAIN_SKILLS" & p3=$!
mica_l1=0; mica_l2=0; mica_l3=0
wait "$p1" || mica_l1=$?
wait "$p2" || mica_l2=$?
wait "$p3" || mica_l3=$?
for method in mica_l1 mica_l2 mica_l3; do
  rc="${!method}"
  if [[ "$rc" != 0 ]]; then
    printf '%s\t%s\tgeneration\t%s\n' "$(date -Is)" "$method" "$rc" \
      >>"$OUT/logs/failures.tsv"
  fi
done

# GPU generation is complete. Export one prediction per frozen ID and run the
# official harness; each evaluator is resumable through its per-case status.
for spec in \
  'lite princeton-nlp/SWE-bench_Lite' \
  'verified_mini princeton-nlp/SWE-bench_Verified'; do
  set -- $spec
  dataset="$1"; hf="$2"
  if [[ "$dataset" == lite ]]; then
    tasks="$QUEUE/mica/latest/lite_test_unresolved.json"
  else
    tasks="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
  fi
  for method in mica_l1 mica_l2 mica_l3; do
    rc="${!method}"
    if [[ "$dataset" == verified_mini && "$rc" != 0 ]]; then
      printf '%s\t%s\t%s\tofficial_eval_skipped\t%s\n' \
        "$(date -Is)" "$dataset" "$method" "$rc" >>"$OUT/logs/failures.tsv"
      continue
    fi
    arm="$OUT/arms/$dataset/$method"
    "$PY" "$PROJECT/scripts/export_latest_rewind_predictions.py" \
      --results "$arm/generation/results.jsonl" --task-ids "$tasks" \
      --output "$arm/predictions.jsonl" --manifest "$arm/prediction_manifest.jsonl" \
      --model-name "qwen36-${dataset}-${method}-corrected"
    if ionice -c3 nice -n 10 "$PY" "$PROJECT/scripts/run_latest_swebench_official_eval.py" \
      --dataset "$hf" --split test --predictions "$arm/predictions.jsonl" \
      --task-ids "$tasks" --run-id "qwen36_${dataset}_${method}_corrected_20260808" \
      --output-dir "$arm/official_eval" --workers 2 --timeout 1800; then
      :
    else
      eval_rc=$?
      printf '%s\t%s\t%s\tofficial_eval\t%s\n' \
        "$(date -Is)" "$dataset" "$method" "$eval_rc" >>"$OUT/logs/failures.tsv"
    fi
  done
done
