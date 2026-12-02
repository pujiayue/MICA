#!/usr/bin/env bash
set -uo pipefail

# GPU 0/1 role: Qwen3.6 MICA.  Continue the two unfinished Lite arms while
# preserving the exact baseline Act budget (500) and frozen test protocol.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_corrected_zero_skills_20260808"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
TASKS="$QUEUE/mica/latest/lite_test_unresolved.json"
TRAJ="$QUEUE/mica/latest/trajectories/lite_test_unresolved"
EMPTY="$PROJECT/data/skills_frozen/empty_zero_20260808"
FROZEN_LITE="$PROJECT/data/skills_frozen/lite_train_frozen_20260724/library.json"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

run_arm() {
  local method="$1" library="$2"
  shift 2
  local arm="$OUT/arms/lite/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory" "$OUT/logs"
  "$PY" "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
    --skills-dir "$EMPTY" --memory-dir "$arm/memory" --library "$library" \
    --locator direct_llm_v2 --max-rounds 3 --act-max-iterations 500 \
    --swebench-only --freeze-skills --exp-tag "lite_${method}" \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --resume-results "$arm/generation/results.jsonl" "$@" \
    >"$OUT/logs/${method}_gpu01_20260807.log" 2>&1
}

run_arm mica_l1 "$EMPTY/library.json" --no-mi & p1=$!
run_arm mica_l2 "$EMPTY/library.json" & p2=$!
run_arm mica_l3 "$FROZEN_LITE" & p3=$!
status=0
wait "$p1" || status=1
wait "$p2" || status=1
wait "$p3" || status=1
exit "$status"
