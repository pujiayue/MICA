#!/usr/bin/env bash
set -uo pipefail

# GPU 4/5 role: Qwen3.6 comparison matrix. AgentTracer resumes its 19/24
# checkpoint; LLM-as-Judge and AdaMAST-inspired use clean 20260808 outputs.
# Every Act replay uses the baseline 500-step configuration on port 8014.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_comparisons_protocol_v2_20260810"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8014_official_unresolved.yaml"
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
LATEST="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest"
PROTOCOL="$PROJECT/data/splits/verified_mini_protocol_20260801"
MINI_PARQUET="/new_disk1/jiayue_pu_data/datasets/SWE-Bench/verified-mini/test-00000-of-00001.parquet"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"

export DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016"
ADAMAST_EVAL_DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$OUT/logs"

# Shared-disk Docker traffic can make a cold load take tens of minutes.
for _ in $(seq 1 720); do
  curl --noproxy '*' -fsS --max-time 3 -H 'Authorization: Bearer token-mica' \
    http://127.0.0.1:8014/v1/models >/dev/null 2>&1 && break
  sleep 5
done
curl --noproxy '*' -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
  http://127.0.0.1:8014/v1/models >/dev/null || exit 3

run_feedback() {
  local dataset="$1" method="$2" tasks="$3" traj="$4" arm="$5"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  "$PY" "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$traj" --task-file "$tasks" \
    --skills-dir "$ZERO" --memory-dir "$arm/memory" \
    --library "$ZERO/library.json" --locator direct_llm_v2 --max-rounds 3 \
    --act-max-iterations 500 --swebench-only \
    --exp-tag "qwen36_${dataset}_${method}_corrected_20260808" \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --resume-results "$arm/generation/results.jsonl" \
    --feedback-baseline "$method" >"$OUT/logs/${dataset}_${method}.log" 2>&1
}

run_adamast() {
  local dataset="$1"
  local arm="$OUT/arms/$dataset/adamast_inspired"
  mkdir -p "$arm/generation"
  while pgrep -af "phase_b_adaptive_taxonomy_monitor.py.*--output-dir $arm/generation" \
      >/dev/null; do
    sleep 30
  done
  if [[ "$dataset" == verified_mini ]]; then
    "$PY" "$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py" \
      --config "$CONFIG" --mini-parquet "$MINI_PARQUET" \
      --test-ids "$PROTOCOL/test_unresolved_frozen.txt" \
      --taxonomy "$LATEST/training/verified_train50/adaptive_taxonomy.json" \
      --output-dir "$arm/generation" --infrastructure-retries 2
  else
    "$PY" "$PROJECT/experiments/final_3layer/scripts/phase_b_adaptive_taxonomy_monitor.py" \
      --config "$CONFIG" --tasks-json "$PROJECT/data/swebench_lite_tasks.json" \
      --test-ids "$QUEUE/mica/latest/lite_test_unresolved.txt" \
      --forbidden-test-ids "$PROJECT/data/splits/lite_test.json" \
      --taxonomy "$LATEST/training/lite_train/adaptive_taxonomy.json" \
      --output-dir "$arm/generation" --benchmark swebench_lite \
      --infrastructure-retries 2
  fi >"$OUT/logs/${dataset}_adamast.log" 2>&1
}

wait_for_existing_feedback() {
  local arm="$1"
  # A repaired launcher may be started while the previous child is still
  # finishing a case.  Never create two writers for the same results.jsonl.
  while pgrep -af "run_ca_rewind_loop.py.*--output-dir $arm/generation" \
      >/dev/null; do
    sleep 30
  done
}

run_feedback_resumable() {
  local dataset="$1" method="$2" tasks="$3" traj="$4" arm="$5"
  wait_for_existing_feedback "$arm"
  run_feedback "$dataset" "$method" "$tasks" "$traj" "$arm"
}

record_failure() {
  local dataset="$1" method="$2" phase="$3" rc="$4"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$dataset" "$method" "$phase" "$rc" \
    >>"$OUT/logs/failures.tsv"
}

validate_adamast_outputs() {
  local arm="$1" tasks="$2"
  local expected results predictions
  expected=$(jq 'length' "$tasks") || return 1
  results="$arm/generation/results.jsonl"
  predictions="$arm/generation/predictions.jsonl"
  [[ -s "$results" && -s "$predictions" ]] || return 1
  [[ "$(jq -s 'length' "$results")" == "$expected" ]] || return 1
  [[ "$(jq -s 'length' "$predictions")" == "$expected" ]] || return 1
  jq -e -s 'all(.[]; ((.error // "") == ""))' "$results" >/dev/null || return 1
  jq -e -s 'all(.[]; ((.generation_error // "") == ""))' "$predictions" >/dev/null || return 1
}

MINI_TASK="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
MINI_TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
LITE_TASK="$QUEUE/mica/latest/lite_test_unresolved.json"
LITE_TRAJ="$QUEUE/mica/latest/trajectories/lite_test_unresolved"

start_incremental_official() {
  local dataset="$1" method="$2" tasks="$3" hf="$4" source_kind="$5" source_path="$6"
  local arm="$OUT/arms/$dataset/$method"
  local eval_root="$arm/official_eval_incremental"
  if pgrep -af "follow_swebench_official_predictions.py.*--eval-root $eval_root" >/dev/null; then
    return
  fi
  mkdir -p "$eval_root"
  nohup env DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock" \
    XDG_RUNTIME_DIR="/tmp/xdg-run-1016" ionice -c3 nice -n 10 \
    "$PY" -u "$PROJECT/scripts/follow_swebench_official_predictions.py" \
      "$source_kind" "$source_path" --select "$tasks" --dataset "$hf" \
      --eval-root "$eval_root" \
      --run-id-prefix "qwen36_${dataset}_${method}_v2" --poll-seconds 30 \
      >"$OUT/logs/${dataset}_${method}_official_incremental.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$OUT/logs/${dataset}_${method}_official_incremental.pid"
}

# Generation and official Docker evaluation are pipelined: as soon as one
# final prediction appears it receives a binary verdict.  Infrastructure-error
# rows remain in the generation retry queue and are not materialized as empty.
for dataset in verified_mini lite; do
  if [[ "$dataset" == verified_mini ]]; then
    tasks="$MINI_TASK"; hf="princeton-nlp/SWE-bench_Verified"
  else
    tasks="$LITE_TASK"; hf="princeton-nlp/SWE-bench_Lite"
  fi
  for method in agenttracer llm_judge; do
    start_incremental_official "$dataset" "$method" "$tasks" "$hf" \
      --rewind-results "$OUT/arms/$dataset/$method/generation/results.jsonl"
  done
  start_incremental_official "$dataset" adamast_inspired "$tasks" "$hf" \
    --predictions "$OUT/arms/$dataset/adamast_inspired/generation/predictions.jsonl"
done

# Every arm is regenerated under the baseline-matched protocol.  The earlier
# AgentTracer checkpoint used a different sampling configuration and remains
# an audit artifact only.
run_feedback_resumable verified_mini agenttracer "$MINI_TASK" "$MINI_TRAJ" \
  "$OUT/arms/verified_mini/agentracer" & p1=$!
run_feedback_resumable verified_mini llm_judge "$MINI_TASK" "$MINI_TRAJ" \
  "$OUT/arms/verified_mini/llm_judge" & p2=$!
run_adamast verified_mini & p3=$!
verified_mini_agenttracer=0; verified_mini_llm_judge=0
verified_mini_adamast_inspired=0
wait "$p1" || verified_mini_agenttracer=$?
wait "$p2" || verified_mini_llm_judge=$?
wait "$p3" || verified_mini_adamast_inspired=$?
[[ "$verified_mini_agenttracer" == 0 ]] || record_failure verified_mini agenttracer generation "$verified_mini_agenttracer"
[[ "$verified_mini_llm_judge" == 0 ]] || record_failure verified_mini llm_judge generation "$verified_mini_llm_judge"
[[ "$verified_mini_adamast_inspired" == 0 ]] || record_failure verified_mini adamast_inspired generation "$verified_mini_adamast_inspired"

# Lite: AgentTracer's old 44-case result remains a historical artifact; run a
# clean matrix so all three methods share the same zero-skill control/version.
run_feedback_resumable lite agenttracer "$LITE_TASK" "$LITE_TRAJ" \
  "$OUT/arms/lite/agentracer" & p4=$!
run_feedback_resumable lite llm_judge "$LITE_TASK" "$LITE_TRAJ" \
  "$OUT/arms/lite/llm_judge" & p5=$!
run_adamast lite & p6=$!
lite_agenttracer=0; lite_llm_judge=0; lite_adamast_inspired=0
wait "$p4" || lite_agenttracer=$?
wait "$p5" || lite_llm_judge=$?
wait "$p6" || lite_adamast_inspired=$?
[[ "$lite_agenttracer" == 0 ]] || record_failure lite agenttracer generation "$lite_agenttracer"
[[ "$lite_llm_judge" == 0 ]] || record_failure lite llm_judge generation "$lite_llm_judge"
[[ "$lite_adamast_inspired" == 0 ]] || record_failure lite adamast_inspired generation "$lite_adamast_inspired"

# Official evaluation starts only after GPU generation to reduce shared-disk
# contention. Runner final_success is never substituted for harness resolved.
for spec in \
  'verified_mini princeton-nlp/SWE-bench_Verified' \
  'lite princeton-nlp/SWE-bench_Lite'; do
  set -- $spec; dataset="$1"; hf="$2"
  if [[ "$dataset" == verified_mini ]]; then tasks="$MINI_TASK"; else tasks="$LITE_TASK"; fi
  for method in agenttracer llm_judge adamast_inspired; do
    generation_rc_var="${dataset}_${method}"
    generation_rc="${!generation_rc_var:-1}"
    if [[ "$generation_rc" != 0 ]]; then
      record_failure "$dataset" "$method" official_eval_skipped "$generation_rc"
      continue
    fi
    arm="$OUT/arms/$dataset/$method"
    if [[ "$method" == adamast_inspired ]]; then
      predictions="$arm/generation/predictions.jsonl"
      if ! validate_adamast_outputs "$arm" "$tasks"; then
        record_failure "$dataset" "$method" official_eval_blocked_invalid_generation 2
        continue
      fi
      eval_docker_host="$ADAMAST_EVAL_DOCKER_HOST"
    else
      "$PY" "$PROJECT/scripts/export_latest_rewind_predictions.py" \
        --results "$arm/generation/results.jsonl" --task-ids "$tasks" \
        --output "$arm/predictions.jsonl" --manifest "$arm/prediction_manifest.jsonl" \
        --model-name "qwen36-${dataset}-${method}-corrected"
      predictions="$arm/predictions.jsonl"
      eval_docker_host="$DOCKER_HOST"
    fi
    if env DOCKER_HOST="$eval_docker_host" ionice -c3 nice -n 10 \
      "$PY" "$PROJECT/scripts/run_latest_swebench_official_eval.py" \
      --dataset "$hf" --split test --predictions "$predictions" \
      --task-ids "$tasks" --run-id "qwen36_${dataset}_${method}_corrected_20260808" \
      --output-dir "$arm/official_eval_corrected_20260808" --workers 2 --timeout 1800; then
      :
    else
      eval_rc=$?
      record_failure "$dataset" "$method" official_eval "$eval_rc"
    fi
  done
done
