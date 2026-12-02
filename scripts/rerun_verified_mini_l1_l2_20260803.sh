#!/usr/bin/env bash
# Targeted recovery for the invalid 0/25 Verified-Mini L1/L2 runs.
# Usage: bash scripts/rerun_verified_mini_l1_l2_20260803.sh mica_l1|mica_l2
set -euo pipefail

METHOD="${1:-}"
if [[ "$METHOD" != "mica_l1" && "$METHOD" != "mica_l2" ]]; then
  echo "usage: $0 mica_l1|mica_l2" >&2
  exit 2
fi

ROOT="/new_disk1/jiayue_pu_data/code_ready"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest"
ARM="$OUT/arms/verified_mini/$METHOD"
CONFIG="$PROJECT/experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
TASKS="$QUEUE/mica/latest/verified_mini_test_unresolved.json"
TRAJ="$QUEUE/mica/latest/trajectories/verified_mini_test_unresolved"
EMPTY_SKILLS="$PROJECT/data/skills_frozen/empty_zero_20260808"
LOG="/tmp/${METHOD}_repair_20260803.log"
PERSISTENT_LOG="$OUT/logs/${METHOD}_repair_20260803.log"
RUN_ID="mica_verified_mini_${METHOD}_repair_20260803"

mkdir -p "$ARM/generation" "$ARM/rewind" "$ARM/memory" "$ARM/official_eval" "$(dirname "$LOG")"

export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

extra_args=(--freeze-skills)
if [[ "$METHOD" == "mica_l1" ]]; then
  extra_args+=(--no-mi)
fi

# Never let an unavailable endpoint degrade into DirectLLM's last-step fallback.
# The durable jobs may be launched while model weights are still loading; they
# begin the frozen experiment only after the exact Qwen3.6 endpoint is healthy.
until curl -fsS --max-time 10 -H 'Authorization: Bearer token-mica' \
  http://127.0.0.1:8010/v1/models | grep -q 'Qwen3.6-35B-A3B'; do
  echo "[$(date -Is)] waiting for healthy Qwen3.6 endpoint on 8010" >>"$LOG"
  sleep 30
done

# Resume only the recognized experiment processes that were temporarily
# paused to drain Docker-disk writes during the one-time model reload.
for pause_file in /tmp/mica_io_pause_pids_20260803 /tmp/mica_io_pause_eval_pids_20260803; do
  [[ -f "$pause_file" ]] || continue
  for paused_pid in $(cat "$pause_file"); do
    [[ -r "/proc/$paused_pid/cmdline" ]] || continue
    paused_cmd="$(tr '\0' ' ' <"/proc/$paused_pid/cmdline")"
    case "$paused_cmd" in
      *qwen35_9b*|*adamast_inspired*) kill -CONT "$paused_pid" 2>/dev/null || true ;;
    esac
  done
done
for docker_pid in 3056301 3056333 3056246 3056207; do
  if [[ -d "/proc/$docker_pid" ]]; then
    kill -CONT "$docker_pid" 2>/dev/null || true
    ionice -c2 -n4 -p "$docker_pid" 2>/dev/null || true
  fi
done

echo "[$(date -Is)] $METHOD fixed generation start" | tee -a "$LOG"
python -u "$PROJECT/scripts/run_ca_rewind_loop.py" \
  --config "$CONFIG" --traj-dir "$TRAJ" --task-file "$TASKS" \
  --skills-dir "$EMPTY_SKILLS" --memory-dir "$ARM/memory" \
  --library "$EMPTY_SKILLS/library.json" --locator direct_llm_v2 \
  --max-rounds 3 --act-max-iterations 500 --swebench-only --exp-tag "verified_mini_${METHOD}_repair_20260803" \
  --output-dir "$ARM/generation" --rewind-output-dir "$ARM/rewind" \
  --resume-results "$ARM/generation/results.jsonl" "${extra_args[@]}" \
  >>"$LOG" 2>&1

python "$PROJECT/scripts/export_latest_rewind_predictions.py" \
  --results "$ARM/generation/results.jsonl" --task-ids "$TASKS" \
  --output "$ARM/predictions.jsonl" --manifest "$ARM/prediction_manifest.jsonl" \
  --model-name "qwen36-verified_mini-${METHOD}-repair-20260803" \
  >>"$LOG" 2>&1

# Official evaluation is deliberately part of the same durable job: an arm is
# not considered repaired merely because the internal test heuristic passed.
python -u "$PROJECT/scripts/run_latest_swebench_official_eval.py" \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --predictions "$ARM/predictions.jsonl" --task-ids "$TASKS" \
  --run-id "$RUN_ID" --output-dir "$ARM/official_eval" \
  --workers 2 --timeout 1800 >>"$LOG" 2>&1

echo "[$(date -Is)] $METHOD fixed generation and official evaluation complete" | tee -a "$LOG"
cp "$LOG" "$PERSISTENT_LOG"

# The last repaired arm hands control back to the ordinary continuous
# supervisor, which can safely proceed to later methods/experiments.
if [[ -f "$OUT/arms/verified_mini/mica_l1/official_eval/OFFICIAL_COMPLETE" \
   && -f "$OUT/arms/verified_mini/mica_l2/official_eval/OFFICIAL_COMPLETE" ]]; then
  rm -f "$PROJECT/.runtime/mica_repair_in_progress"
  if ! pgrep -af 'continuous_experiment_supervisor_20260801.sh' >/dev/null; then
    nohup bash "$PROJECT/scripts/continuous_experiment_supervisor_20260801.sh" \
      >"/tmp/mica_continuous_supervisor_restarted_20260803.log" 2>&1 </dev/null &
  fi
fi
