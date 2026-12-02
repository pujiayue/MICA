#!/usr/bin/env bash
set -uo pipefail

# Priority matrix: four independent Qwen3.6 feedback arms over the exact same
# unresolved Verified-Mini IDs.  Each replay keeps the baseline action budget
# (500), Docker workspace, model endpoint and temperature/config unchanged.
# Qwen3.5 baseline is intentionally not touched by this launcher.

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PYTHON_BIN="$BENCH/.venv/bin/python"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_priority_matrix_20260806"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
TASKS="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
EMPTY="$PROJECT/data/skills_frozen/empty_zero_20260808"
LIB="$EMPTY/library.json"
TRAIN_SKILLS="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest/training/verified_train50/skills"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

mkdir -p "$OUT/logs" "$OUT/arms"
[[ -s "$TASKS" ]] || { echo "missing task file: $TASKS" >&2; exit 2; }
[[ -d "$TRAJ" ]] || { echo "missing trajectory dir: $TRAJ" >&2; exit 2; }

run_mica_arm() {
  local method="$1" skills="$2"
  local arm="$OUT/arms/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  local -a common=(
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS"
    --skills-dir "$skills" --memory-dir "$arm/memory" --library "$LIB"
    --locator direct_llm_v2 --max-rounds 3 --act-max-iterations 500
    --swebench-only --exp-tag "qwen36_${method}_20260806"
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind"
  )
  common+=(--freeze-skills)
  if [[ "$method" == "mica_l1" ]]; then
    "$PYTHON_BIN" "$PROJECT/scripts/run_ca_rewind_loop.py" "${common[@]}" \
      --no-mi >"$OUT/logs/${method}.log" 2>&1
  else
    "$PYTHON_BIN" "$PROJECT/scripts/run_ca_rewind_loop.py" "${common[@]}" \
      >"$OUT/logs/${method}.log" 2>&1
  fi
}

run_agenttracer() {
  local arm="$OUT/arms/agentracer"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  "$PYTHON_BIN" "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
    --skills-dir "$EMPTY" --memory-dir "$arm/memory" --library "$LIB" \
    --locator direct_llm_v2 --max-rounds 3 --act-max-iterations 500 \
    --swebench-only --exp-tag qwen36_agentracer_20260806 \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --feedback-baseline agenttracer >"$OUT/logs/agentracer.log" 2>&1
}

declare -A pids
run_mica_arm mica_l1 "$EMPTY" & pids[mica_l1]=$!
run_mica_arm mica_l2 "$EMPTY" & pids[mica_l2]=$!
run_mica_arm mica_l3 "$TRAIN_SKILLS" & pids[mica_l3]=$!
run_agenttracer & pids[agentracer]=$!

status=0
for method in mica_l1 mica_l2 mica_l3 agenttracer; do
  if wait "${pids[$method]}"; then
    echo "[$(date -Is)] completed $method"
  else
    echo "[$(date -Is)] failed $method" >&2
    status=1
  fi
done
exit "$status"
