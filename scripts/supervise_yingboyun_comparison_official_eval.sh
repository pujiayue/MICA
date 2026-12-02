#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
TASK_IDS="$BASE/frozen/test_unresolved.json"
PREDICTIONS="$BASE/official_eval/predictions"
OUTPUT="$BASE/official_eval/evaluation"
LOG="$BASE/official_eval/supervisor.log"
STATUS="$BASE/official_eval/supervisor.status"
PID_FILE="$BASE/official_eval/supervisor.pid"
LOCK_FILE="$BASE/official_eval/supervisor.lock"
EVALUATOR="$CODE/scripts/run_yingboyun_comparison_official_eval.py"
BUILDKIT_WORKER="$CODE/scripts/run_yingboyun_lite_buildkit_case.py"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"
IMAGE_MANIFEST="$CODE/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT=/root/data/swebench_lite_official_images
DATASET_JSON="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
HARNESS_PYTHON="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
WORKERS=${MICA_COMPARISON_EVAL_WORKERS:-2}
RETRY_SECONDS=${MICA_COMPARISON_EVAL_RETRY_SECONDS:-60}

MODELS=(
  gptoss20b-agenttracer-v2-test106
  gptoss20b-llm-as-judge-test106
  gptoss20b-adamast-inspired-test106
)

mkdir -p "$OUTPUT"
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

test -x "$EVALUATOR"
test -s "$BUILDKIT_WORKER" -a -s "$TASK_IDS" -a -s "$IMAGE_MANIFEST"
test -x "$HARNESS_PYTHON" -a -s "$DATASET_JSON"
for model in "${MODELS[@]}"; do
  test -s "$PREDICTIONS/$model/predictions.jsonl"
done

model_args=()
for model in "${MODELS[@]}"; do model_args+=(--model "$model"); done

while [[ ! -e "$OUTPUT/OFFICIAL_TERMINAL" ]]; do
  docker_socket=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)
  if [[ -z "$docker_socket" ]]; then
    write_status waiting_for_dind "DinD socket unavailable"
    sleep "$RETRY_SECONDS"
    continue
  fi
  write_status evaluating "official TestSpec/grading via BuildKit; three methods x 106 cases"
  python3 -S "$EVALUATOR" \
    --master-select "$TASK_IDS" \
    --predictions-root "$PREDICTIONS" \
    --output-root "$OUTPUT" \
    --image-manifest "$IMAGE_MANIFEST" \
    --image-root "$IMAGE_ROOT" \
    --dataset-json "$DATASET_JSON" \
    --python "$HARNESS_PYTHON" \
    --docker-host "unix://$docker_socket" \
    --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" \
    --workers "$WORKERS" --timeout 1800 --max-eval-attempts 3 \
    --retry-seconds "$RETRY_SECONDS" "${model_args[@]}" \
    >>"$LOG" 2>&1
  rc=$?
  [[ -e "$OUTPUT/OFFICIAL_TERMINAL" ]] && break
  write_status retrying "evaluator exited rc=$rc; retrying from durable statuses"
  sleep "$RETRY_SECONDS"
done

if [[ -e "$OUTPUT/OFFICIAL_COMPLETE" ]]; then
  write_status complete "318/318 official binary outcomes complete"
else
  write_status complete_with_eval_errors "terminal statuses include eval_error"
fi
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
