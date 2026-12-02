#!/usr/bin/env bash
set -euo pipefail

cd /new_disk1/jiayue_pu_data/code_ready

STAMP="20260628_full300"
LOG_DIR="logs/e70_full_ab_${STAMP}"
mkdir -p "$LOG_DIR"

TASK_FILE="data/swebench_lite_task_ids_300.json"
CONFIG="experiments/final_3layer/config.yaml"
TRAJ_DIR="data/trajectories/test"
SKILL_LIBRARY="experiments/final_3layer/data/skills/library_diverse_v2.json"
PRINCIPLE_LIBRARY="experiments/final_3layer/data/skills/library_diverse_v2_principles.json"

COMMON_ARGS=(
  --config "$CONFIG"
  --traj-dir "$TRAJ_DIR"
  --task-file "$TASK_FILE"
  --swebench-only
  --library "$SKILL_LIBRARY"
  --freeze-skills
  --no-skill-evol
  --locator direct_llm_v2
  --max-rounds 1
)

echo "[$(date '+%F %T')] E70 full A/B starts"
echo "Task file: $TASK_FILE"
echo "Step-wise run first; no-stepwise control queued after it."

python3 scripts/run_ca_rewind_loop.py \
  "${COMMON_ARGS[@]}" \
  --skills-dir "data/e70_full300_stepwise_skills_${STAMP}" \
  --memory-dir "data/e70_full300_stepwise_memory_${STAMP}" \
  --principle-library "$PRINCIPLE_LIBRARY" \
  --stepwise-principles \
  --principle-top-k 1 \
  --principle-threshold 0.28 \
  --principle-max-injections 4 \
  --exp-tag "e70_stepwise_principle_swebench300_${STAMP}" \
  2>&1 | tee -a "$LOG_DIR/stepwise.log"

echo "[$(date '+%F %T')] Step-wise run finished; starting no-stepwise control"

python3 scripts/run_ca_rewind_loop.py \
  "${COMMON_ARGS[@]}" \
  --skills-dir "data/e70_full300_control_skills_${STAMP}" \
  --memory-dir "data/e70_full300_control_memory_${STAMP}" \
  --exp-tag "e70_no_stepwise_control_swebench300_${STAMP}" \
  2>&1 | tee -a "$LOG_DIR/control.log"

echo "[$(date '+%F %T')] E70 full A/B finished"
