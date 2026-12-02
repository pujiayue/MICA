#!/usr/bin/env bash
set -uo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
PROTOCOL="$PROJECT/data/splits/verified_mini_protocol_20260801"
MINI_PARQUET="/new_disk1/jiayue_pu_data/datasets/SWE-Bench/verified-mini/test-00000-of-00001.parquet"
EMPTY_SKILLS="$PROJECT/data/skills_frozen/empty_zero_20260808"
EMPTY_LIBRARY="$EMPTY_SKILLS/library.json"
LITE_LIBRARY="$PROJECT/data/skills_frozen/lite_train_frozen_20260724/library.json"
LITE_SKILLS="$EMPTY_SKILLS"
TRAIN_SKILLS="$OUT/training/verified_train50/skills"
TRAIN_MEMORY="$OUT/training/verified_train50/memory"
TRAIN_RESULTS="$OUT/training/verified_train50/generation"
TRAIN_REWIND="$OUT/training/verified_train50/rewind"
TAXONOMY="$OUT/training/verified_train50/adaptive_taxonomy.json"
LITE_TAXONOMY="$OUT/training/lite_train/adaptive_taxonomy.json"

mkdir -p "$OUT/logs" "$OUT/arms" "$OUT/training" "$QUEUE/gate"
log="$OUT/logs/latest_mica_matrix.log"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

log_line() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"
}

retry_stage() {
  local name="$1"
  shift
  while true; do
    log_line "stage=$name start"
    "$@" >>"$log" 2>&1
    local rc=$?
    if [[ "$rc" == "0" ]]; then
      log_line "stage=$name complete"
      return 0
    fi
    log_line "stage=$name rc=$rc; retry in 60s"
    sleep 60
  done
}

record_act_only() {
  local dataset="$1"
  local task_file="$2"
  local arm="$OUT/arms/${dataset}/act_only_frozen"
  mkdir -p "$arm/official_eval"
  python - "$task_file" "$arm" "$dataset" <<'PY'
import json
import pathlib
import sys

task_file, arm_raw, dataset = sys.argv[1:]
ids = json.loads(pathlib.Path(task_file).read_text())
arm = pathlib.Path(arm_raw)
rows = [{"instance_id": value, "status": "unresolved"} for value in ids]
(arm / "official_eval/status.jsonl").write_text(
    "\n".join(json.dumps(row) for row in rows) + "\n"
)
summary = {
    "schema_version": 1,
    "method": "act_only_frozen_qwen36_official_baseline",
    "dataset": dataset,
    "denominator": "official Act-only unresolved subset",
    "total": len(ids),
    "binary": len(ids),
    "resolved": 0,
    "unresolved": len(ids),
    "eval_error": 0,
}
(arm / "official_eval/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(arm / "official_eval/OFFICIAL_COMPLETE").touch()
PY
}

start_official_eval() {
  local arm_name="$1"
  local dataset_hf="$2"
  local task_file="$3"
  local predictions="$4"
  local arm_dir="$5"
  local eval_dir="$arm_dir/official_eval"
  local run_id="mica_latest_${arm_name}_20260801"
  mkdir -p "$eval_dir"
  [[ -f "$eval_dir/OFFICIAL_COMPLETE" ]] && return 0
  if pgrep -af "run_latest_swebench_official_eval.py.*--run-id ${run_id}" >/dev/null; then
    return 0
  fi
  # Bound Docker/CPU pressure while the next GPU arm is generating. Pending
  # evaluators are started by wait_for_official_matrix as slots become free.
  local active_eval
  active_eval="$(pgrep -af 'python.*run_latest_swebench_official_eval.py' | wc -l)"
  if (( active_eval >= 2 )); then
    log_line "official evaluator deferred arm=$arm_name active=$active_eval"
    return 0
  fi
  nohup python -u "$PROJECT/scripts/run_latest_swebench_official_eval.py" \
    --dataset "$dataset_hf" --split test --predictions "$predictions" \
    --task-ids "$task_file" --run-id "$run_id" --output-dir "$eval_dir" \
    --workers 2 --timeout 1800 >"$eval_dir/evaluator.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$eval_dir/evaluator.pid"
  log_line "official evaluator started arm=$arm_name pid=$!"
}

run_rewind_arm() {
  local dataset="$1"
  local dataset_hf="$2"
  local method="$3"
  local task_file="$4"
  local traj_dir="$5"
  local skills_dir="$6"
  local library="$7"
  shift 7
  local arm_name="${dataset}_${method}"
  local arm="$OUT/arms/$dataset/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  python "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$traj_dir" --task-file "$task_file" \
    --skills-dir "$skills_dir" --memory-dir "$arm/memory" --library "$library" \
    --locator direct_llm_v2 --max-rounds 3 --act-max-iterations 500 --swebench-only \
    --exp-tag "$arm_name" --output-dir "$arm/generation" \
    --rewind-output-dir "$arm/rewind" --resume-results "$arm/generation/results.jsonl" \
    "$@"
  local rc=$?
  [[ "$rc" == "0" ]] || return "$rc"
  python "$PROJECT/scripts/export_latest_rewind_predictions.py" \
    --results "$arm/generation/results.jsonl" --task-ids "$task_file" \
    --output "$arm/predictions.jsonl" --manifest "$arm/prediction_manifest.jsonl" \
    --model-name "qwen36-${arm_name}"
  rc=$?
  [[ "$rc" == "0" ]] || return "$rc"
  start_official_eval "$arm_name" "$dataset_hf" "$task_file" \
    "$arm/predictions.jsonl" "$arm"
}

run_adaptive_arm() {
  local task_file="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
  local ids_file="$PROTOCOL/test_unresolved_frozen.txt"
  local arm_name="verified_mini_adamast_inspired"
  local arm="$OUT/arms/verified_mini/adamast_inspired"
  mkdir -p "$arm/generation"
  python "$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py" \
    --config "$CONFIG" --mini-parquet "$MINI_PARQUET" --test-ids "$ids_file" \
    --taxonomy "$TAXONOMY" --output-dir "$arm/generation"
  local rc=$?
  [[ "$rc" == "0" ]] || return "$rc"
  local expected generated
  expected="$(jq 'length' "$task_file")"
  generated="$(jq -r '.instance_id' "$arm/generation/predictions.jsonl" 2>/dev/null | sort -u | wc -l)"
  [[ "$generated" == "$expected" ]] || return 6
  start_official_eval "$arm_name" "princeton-nlp/SWE-bench_Verified" \
    "$task_file" "$arm/generation/predictions.jsonl" "$arm"
}

run_lite_adaptive_arm() {
  local arm_name="lite_adamast_inspired"
  local arm="$OUT/arms/lite/adamast_inspired"
  mkdir -p "$arm/generation"
  python "$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py" \
    --config "$CONFIG" --tasks-json "$PROJECT/data/swebench_lite_tasks.json" \
    --test-ids "$QUEUE/mica/latest/lite_test_unresolved.txt" \
    --forbidden-test-ids "$PROJECT/data/splits/lite_test.json" \
    --taxonomy "$LITE_TAXONOMY" --output-dir "$arm/generation" \
    --benchmark swebench_lite
  local rc=$?
  [[ "$rc" == "0" ]] || return "$rc"
  local expected generated
  expected="$(jq 'length' "$LITE_TASK")"
  generated="$(jq -r '.instance_id' "$arm/generation/predictions.jsonl" 2>/dev/null | sort -u | wc -l)"
  [[ "$generated" == "$expected" ]] || return 6
  start_official_eval "$arm_name" "princeton-nlp/SWE-bench_Lite" \
    "$LITE_TASK" "$arm/generation/predictions.jsonl" "$arm"
}

wait_for_official_matrix() {
  local missing
  while true; do
    missing=0
    for spec in \
      'verified_mini agenttracer princeton-nlp/SWE-bench_Verified' \
      'verified_mini llm_judge princeton-nlp/SWE-bench_Verified' \
      'verified_mini adamast_inspired princeton-nlp/SWE-bench_Verified' \
      'verified_mini mica_l1 princeton-nlp/SWE-bench_Verified' \
      'verified_mini mica_l2 princeton-nlp/SWE-bench_Verified' \
      'verified_mini mica_l3 princeton-nlp/SWE-bench_Verified' \
      'lite agenttracer princeton-nlp/SWE-bench_Lite' \
      'lite llm_judge princeton-nlp/SWE-bench_Lite' \
      'lite adamast_inspired princeton-nlp/SWE-bench_Lite' \
      'lite mica_l1 princeton-nlp/SWE-bench_Lite' \
      'lite mica_l2 princeton-nlp/SWE-bench_Lite' \
      'lite mica_l3 princeton-nlp/SWE-bench_Lite'; do
      set -- $spec
      local dataset="$1" method="$2" dataset_hf="$3"
      local arm="$OUT/arms/$dataset/$method"
      local tasks predictions
      if [[ "$dataset" == "verified_mini" ]]; then
        tasks="$MINI_TASK"
      else
        tasks="$LITE_TASK"
      fi
      if [[ "$method" == "adamast_inspired" ]]; then
        predictions="$arm/generation/predictions.jsonl"
      else
        predictions="$arm/predictions.jsonl"
      fi
      if [[ ! -f "$arm/official_eval/OFFICIAL_COMPLETE" ]]; then
        missing=$((missing + 1))
        start_official_eval "${dataset}_${method}" "$dataset_hf" \
          "$tasks" "$predictions" "$arm"
      fi
    done
    [[ "$missing" == "0" ]] && return 0
    log_line "official matrix pending arms=$missing"
    sleep 120
  done
}

trap 'log_line "latest MICA matrix received stop signal"; exit 0' TERM INT

python "$PROJECT/scripts/prepare_continuous_case_queues_20260801.py" >>"$log" 2>&1
if ! grep -qx ready "$QUEUE/gate/qwen36_core_binary_ready"; then
  log_line "Qwen3.6 core binary gate is not ready; refusing MICA start"
  exit 3
fi

retry_stage freeze_verified_mini \
  python "$PROJECT/scripts/prepare_verified_mini_protocol.py" --freeze
retry_stage export_latest_queues \
  python "$PROJECT/scripts/prepare_mica_unresolved_queue_20260801.py"

MINI_TASK="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
MINI_TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
TRAIN_TASK="$QUEUE/mica/latest/verified_train50_nonmini_unresolved.json"
TRAIN_TRAJ="$QUEUE/mica/latest/trajectories/verified_train50_nonmini_unresolved"
LITE_TASK="$QUEUE/mica/latest/lite_test_unresolved.json"
LITE_TRAJ="$QUEUE/mica/latest/trajectories/lite_test_unresolved"
LITE_TRAIN_TASK="$QUEUE/mica/latest/lite_train_unresolved.json"
LITE_TRAIN_TRAJ="$QUEUE/mica/latest/trajectories/lite_train_unresolved"

record_act_only verified_mini "$MINI_TASK"
record_act_only lite "$LITE_TASK"

# Training data is always disjoint from Mini50.  It may update only this
# isolated training skill directory; every test arm is read-only/frozen.
retry_stage verified_train50_skills python "$PROJECT/scripts/run_ca_rewind_loop.py" \
  --config "$CONFIG" --traj-dir "$TRAIN_TRAJ" --task-file "$TRAIN_TASK" \
  --skills-dir "$TRAIN_SKILLS" --memory-dir "$TRAIN_MEMORY" \
  --library "$EMPTY_LIBRARY" --locator direct_llm_v2 --max-rounds 3 \
  --act-max-iterations 500 --swebench-only --exp-tag verified_train50_skill_induction \
  --output-dir "$TRAIN_RESULTS" --rewind-output-dir "$TRAIN_REWIND" \
  --resume-results "$TRAIN_RESULTS/results.jsonl"

if [[ ! -f "$TAXONOMY" ]] || [[ "$(jq -r '.status // empty' "$TAXONOMY" 2>/dev/null)" != "frozen" ]]; then
  retry_stage verified_train50_taxonomy \
    python "$PROJECT/experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py" \
      --config "$CONFIG" --traj-dir "$TRAIN_TRAJ" \
      --train-ids "$PROTOCOL/train50_nonmini_unresolved_frozen.txt" \
      --forbidden-test-ids "$PROTOCOL/mini50_all_frozen.txt" \
      --output "$TAXONOMY" --expected-traces 50
fi

if [[ ! -f "$LITE_TAXONOMY" ]] || [[ "$(jq -r '.status // empty' "$LITE_TAXONOMY" 2>/dev/null)" != "frozen" ]]; then
  LITE_TRAIN_COUNT="$(jq 'length' "$LITE_TRAIN_TASK")"
  retry_stage lite_train_taxonomy \
    python "$PROJECT/experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py" \
      --config "$CONFIG" --traj-dir "$LITE_TRAIN_TRAJ" \
      --train-ids "$QUEUE/mica/latest/lite_train_unresolved.txt" \
      --forbidden-test-ids "$PROJECT/data/splits/lite_test.json" \
      --output "$LITE_TAXONOMY" --expected-traces "$LITE_TRAIN_COUNT"
fi

# Primary Verified-Mini matrix: every arm uses the exact same frozen ID hash.
retry_stage verified_mini_agenttracer run_rewind_arm verified_mini \
  princeton-nlp/SWE-bench_Verified agenttracer "$MINI_TASK" "$MINI_TRAJ" \
  "$EMPTY_SKILLS" "$EMPTY_LIBRARY" --feedback-baseline agenttracer
retry_stage verified_mini_llm_judge run_rewind_arm verified_mini \
  princeton-nlp/SWE-bench_Verified llm_judge "$MINI_TASK" "$MINI_TRAJ" \
  "$EMPTY_SKILLS" "$EMPTY_LIBRARY" --feedback-baseline llm_judge
retry_stage verified_mini_adamast run_adaptive_arm
retry_stage verified_mini_mica_l1 run_rewind_arm verified_mini \
  princeton-nlp/SWE-bench_Verified mica_l1 "$MINI_TASK" "$MINI_TRAJ" \
  "$EMPTY_SKILLS" "$EMPTY_LIBRARY" --freeze-skills --no-mi
retry_stage verified_mini_mica_l2 run_rewind_arm verified_mini \
  princeton-nlp/SWE-bench_Verified mica_l2 "$MINI_TASK" "$MINI_TRAJ" \
  "$EMPTY_SKILLS" "$EMPTY_LIBRARY" --freeze-skills
retry_stage verified_mini_mica_l3 run_rewind_arm verified_mini \
  princeton-nlp/SWE-bench_Verified mica_l3 "$MINI_TASK" "$MINI_TRAJ" \
  "$TRAIN_SKILLS" "$EMPTY_LIBRARY" --freeze-skills

# Lite remains the secondary established test100 recovery matrix.  Its L3 uses
# only the already-frozen Lite-train library; no Mini/Verified training leaks in.
retry_stage lite_agenttracer run_rewind_arm lite princeton-nlp/SWE-bench_Lite \
  agenttracer "$LITE_TASK" "$LITE_TRAJ" "$EMPTY_SKILLS" "$EMPTY_LIBRARY" \
  --feedback-baseline agenttracer
retry_stage lite_llm_judge run_rewind_arm lite princeton-nlp/SWE-bench_Lite \
  llm_judge "$LITE_TASK" "$LITE_TRAJ" "$EMPTY_SKILLS" "$EMPTY_LIBRARY" \
  --feedback-baseline llm_judge
retry_stage lite_adamast run_lite_adaptive_arm
retry_stage lite_mica_l1 run_rewind_arm lite princeton-nlp/SWE-bench_Lite \
  mica_l1 "$LITE_TASK" "$LITE_TRAJ" "$EMPTY_SKILLS" "$EMPTY_LIBRARY" \
  --freeze-skills --no-mi
retry_stage lite_mica_l2 run_rewind_arm lite princeton-nlp/SWE-bench_Lite \
  mica_l2 "$LITE_TASK" "$LITE_TRAJ" "$EMPTY_SKILLS" "$EMPTY_LIBRARY" \
  --freeze-skills
retry_stage lite_mica_l3 run_rewind_arm lite princeton-nlp/SWE-bench_Lite \
  mica_l3 "$LITE_TASK" "$LITE_TRAJ" "$LITE_SKILLS" "$LITE_LIBRARY" \
  --freeze-skills

touch "$QUEUE/gate/mica_matrix_generation_complete"
touch "$QUEUE/gate/mica_lane_gpu_released"
log_line "all latest MICA GPU stages complete; lane released to Qwen3.6 Hybrid tail"

wait_for_official_matrix
touch "$QUEUE/gate/mica_matrix_official_complete"
# Compatibility marker now means the full latest matrix, not an incomplete
# legacy subset.
touch "$QUEUE/gate/mica_lane_core_complete"
log_line "latest MICA matrix officially complete"
