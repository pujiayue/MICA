#!/usr/bin/env bash
set -uo pipefail

# Targeted recovery for transient CA/locator serving failures in the frozen
# Qwen3.6 Verified-Mini MICA matrix. The stable ledger is updated by task ID;
# semantic outcomes are skipped, while transient failures are reprocessed.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_corrected_zero_skills_20260808"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
ZERO="$PROJECT/data/skills_frozen/empty_zero_20260808"
TRAIN_SKILLS="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest/training/verified_train50/skills"
PY="$ROOT/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
TASKS="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
LOGS="$OUT/logs"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$LOGS"

until curl --noproxy '*' -fsS --max-time 10 \
  -H 'Authorization: Bearer token-mica' \
  http://127.0.0.1:8010/v1/models | grep -q 'Qwen3.6-35B-A3B'; do
  printf '[%s] waiting for Qwen3.6 endpoint 8010\n' "$(date -Is)"
  sleep 15
done

run_arm() {
  local method="$1" skills="$2"
  local arm="$OUT/arms/verified_mini/$method"
  mkdir -p "$arm/generation" "$arm/rewind" "$arm/memory"
  "$PY" -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
    --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
    --skills-dir "$skills" --memory-dir "$arm/memory" \
    --library "$ZERO/library.json" --locator direct_llm_v2 --max-rounds 3 \
    --act-max-iterations 500 --swebench-only --freeze-skills \
    --exp-tag "verified_mini_${method}_serving_recovery_20260809" \
    --output-dir "$arm/generation" --rewind-output-dir "$arm/rewind" \
    --resume-results "$arm/generation/results.jsonl"
}

run_arm mica_l2 "$ZERO" >"$LOGS/verified_mica_l2_serving_recovery_20260809.log" 2>&1 &
p2=$!
run_arm mica_l3 "$TRAIN_SKILLS" >"$LOGS/verified_mica_l3_serving_recovery_20260809.log" 2>&1 &
p3=$!

status=0
wait "$p2" || status=1
wait "$p3" || status=1
printf '[%s] generation recovery finished status=%s\n' "$(date -Is)" "$status"
exit "$status"
