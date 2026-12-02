#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b
TASK_IDS="$BASE/frozen/test_unresolved.json"
PREDICTIONS="$BASE/official_eval/predictions"
OUTPUT="$BASE/official_eval/evaluation"
LOG="$BASE/official_eval/supervisor.log"
STATUS="$BASE/official_eval/supervisor.status"
PID_FILE="$BASE/official_eval/supervisor.pid"
LOCK_FILE="$BASE/official_eval/supervisor.lock"
PREPARER="$CODE/scripts/prepare_yingboyun_comparison_official_predictions.py"
EXPORTER="$CODE/scripts/export_latest_rewind_predictions.py"
EVALUATOR="$CODE/scripts/run_yingboyun_comparison_official_eval.py"
BUILDKIT_WORKER="$CODE/scripts/run_yingboyun_lite_buildkit_case.py"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"
IMAGE_MANIFEST="$CODE/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT=/root/data/swebench_lite_official_images
DATASET_JSON="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
HARNESS_PYTHON="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
# Skills validation and this evaluator share one managed DinD/BuildKit daemon.
# Keep one evaluator worker while GPU-backed Skills/L1-L3 is active so official
# CPU grading cannot starve the GPU pipeline at its required validation gates.
WORKERS=${MICA_COMPARISON_EVAL_WORKERS:-1}
RETRY_SECONDS=${MICA_COMPARISON_EVAL_RETRY_SECONDS:-60}

MODELS=(
  qwen35-4b-agenttracer-v2-test75
  qwen35-4b-llm-as-judge-test75
  qwen35-4b-adamast-inspired-test75
)

mkdir -p "$OUTPUT" "$PREDICTIONS"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"

write_status() {
  local state=$1 note=${2:-} tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\nworkers=%s\noutput=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" "$WORKERS" "$OUTPUT" "$note" >"$tmp"
  mv -f "$tmp" "$STATUS"
}
cleanup() { rm -f "$PID_FILE"; }
trap cleanup EXIT
trap 'write_status stopped "termination requested"; exit 0' TERM INT

test -s "$TASK_IDS" -a -x "$PREPARER" -a -x "$EXPORTER" -a -x "$EVALUATOR"
test -s "$BUILDKIT_WORKER" -a -s "$IMAGE_MANIFEST" -a -x "$HARNESS_PYTHON" -a -s "$DATASET_JSON"

while [[ ! -s "$PREDICTIONS/manifest.json" ]]; do
  write_status freezing_predictions "auditing three Qwen methods x 75 frozen cases"
  python3 -S "$PREPARER" \
    --task-ids "$TASK_IDS" \
    --agent-results "$BASE/arms/agenttracer_v2/generation/results.jsonl" \
    --judge-results "$BASE/arms/llm_as_judge/generation/results.jsonl" \
    --adamast-predictions "$BASE/arms/adamast_inspired/generation/predictions.jsonl" \
    --exporter "$EXPORTER" --output-root "$PREDICTIONS" \
    --model-prefix qwen35-4b --expected 75 \
    --subset-label "frozen Qwen3.5-4B baseline-official-unresolved test subset with replayable trajectories" \
    >>"$LOG" 2>&1 && break
  write_status waiting_for_predictions "prediction audit failed; durable generation may still be converging"
  sleep "$RETRY_SECONDS"
done

for model in "${MODELS[@]}"; do test -s "$PREDICTIONS/$model/predictions.jsonl"; done
model_args=(); for model in "${MODELS[@]}"; do model_args+=(--model "$model"); done

while [[ ! -e "$OUTPUT/OFFICIAL_TERMINAL" ]]; do
  docker_socket=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)
  if [[ -z "$docker_socket" ]]; then
    write_status waiting_for_dind "DinD socket unavailable"
    sleep "$RETRY_SECONDS"
    continue
  fi
  write_status evaluating "official TestSpec/grading via BuildKit; three methods x 75 cases"
  python3 -S "$EVALUATOR" \
    --master-select "$TASK_IDS" --predictions-root "$PREDICTIONS" \
    --output-root "$OUTPUT" --image-manifest "$IMAGE_MANIFEST" \
    --image-root "$IMAGE_ROOT" --dataset-json "$DATASET_JSON" \
    --python "$HARNESS_PYTHON" --docker-host "unix://$docker_socket" \
    --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" \
    --workers "$WORKERS" --timeout 1800 --max-eval-attempts 3 \
    --retry-seconds "$RETRY_SECONDS" "${model_args[@]}" >>"$LOG" 2>&1
  rc=$?
  [[ -e "$OUTPUT/OFFICIAL_TERMINAL" ]] && break
  write_status retrying "evaluator exited rc=$rc; retrying from durable statuses"
  sleep "$RETRY_SECONDS"
done

if [[ -e "$OUTPUT/OFFICIAL_COMPLETE" ]]; then
  write_status complete "225/225 official binary outcomes complete"
else
  write_status complete_with_eval_errors "terminal statuses include eval_error"
fi
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
