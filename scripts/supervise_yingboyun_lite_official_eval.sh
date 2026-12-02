#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_lite_official_eval}"
POLL_SECONDS="${POLL_SECONDS:-60}"
RETRY_SECONDS="${RETRY_SECONDS:-300}"
WORKERS="${WORKERS:-1}"

FAILED_SEQUENCE_STATUS="${FAILED_SEQUENCE_STATUS:-/root/data/mica_experiments/yingboyun_lite_failed_reruns/sequence.status}"
MASTER_SELECT="${MASTER_SELECT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300/preparation/select/swe_lite_full300.txt}"
GPT_BASE_ROOT="${GPT_BASE_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_full300/baseline/gptoss20b-swe-lite-full300-base-seed20260727}"
GPT_RERUN_ROOT="${GPT_RERUN_ROOT:-/root/data/mica_experiments/gptoss20b_swe_lite_failed_rerun/baseline/gptoss20b-swe-lite-failed-rerun-after-qwen-base-seed20260727}"
QWEN_BASE_ROOT="${QWEN_BASE_ROOT:-/root/data/mica_experiments/qwen35_4b_swe_lite_full300/baseline/qwen35-4b-swe-lite-full300-base-seed20260727}"
QWEN_RERUN_ROOT="${QWEN_RERUN_ROOT:-/root/data/mica_experiments/qwen35_4b_swe_lite_failed_rerun/baseline/qwen35-4b-swe-lite-failed-rerun-after-full300-base-seed20260727}"

PREDICTIONS_ROOT="$ROOT/predictions"
EVAL_ROOT="$ROOT/evaluation"
STATUS="$ROOT/supervisor.status"
LOG="$ROOT/supervisor.log"
PID_FILE="$ROOT/supervisor.pid"
LOCK_FILE="$ROOT/supervisor.lock"
EXPORTER="$REPO_ROOT/scripts/export_yingboyun_lite_final_predictions.py"
EVALUATOR="$REPO_ROOT/scripts/run_yingboyun_lite_official_eval.py"
BUILDKIT_WORKER="$REPO_ROOT/scripts/run_yingboyun_lite_buildkit_case.py"
RESULTS_UPDATER="$REPO_ROOT/scripts/update_yingboyun_experiment_results_latest.py"
IMAGE_MANIFEST="$REPO_ROOT/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT="/root/data/swebench_lite_official_images"
DATASET_JSON="$REPO_ROOT/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
HARNESS_PYTHON="$REPO_ROOT/integrations/openhands-benchmarks/.venv/bin/python"

mkdir -p "$ROOT" "$PREDICTIONS_ROOT" "$EVAL_ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "another official-eval supervisor owns $LOCK_FILE" >&2
  exit 1
fi
printf '%s\n' "$$" > "$PID_FILE"

field() {
  sed -n "s/^$2=//p" "$1" 2>/dev/null | head -1
}

count_terminal() {
  local run_root="$1" done_count failed_count
  done_count="$(find "$run_root/state/done" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l)"
  failed_count="$(find "$run_root/state/failed" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l)"
  printf '%s\n' "$((done_count + failed_count))"
}

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\ngpt_base_terminal=%s\nqwen_base_terminal=%s\nfailed_rerun_sequence=%s\npredictions_manifest=%s\nevaluation_summary=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" \
    "$(count_terminal "$GPT_BASE_ROOT")" \
    "$(count_terminal "$QWEN_BASE_ROOT")" \
    "$(field "$FAILED_SEQUENCE_STATUS" state)" \
    "$PREDICTIONS_ROOT/manifest.json" "$EVAL_ROOT/summary.json" "$note" > "$tmp"
  mv -f "$tmp" "$STATUS"
}

cleanup() { rm -f "$PID_FILE"; }
trap cleanup EXIT
trap 'write_status stopped "termination requested"; exit 0' TERM INT

test -x "$EXPORTER" -a -x "$EVALUATOR" -a -x "$HARNESS_PYTHON"
test -s "$BUILDKIT_WORKER"
test -s "$MASTER_SELECT" -a -s "$IMAGE_MANIFEST" -a -s "$DATASET_JSON"
test "$(grep -cve '^[[:space:]]*$' "$MASTER_SELECT")" -eq 300
test "$(($(wc -l < "$IMAGE_MANIFEST") - 1))" -eq 300

while [[ "$(field "$FAILED_SEQUENCE_STATUS" state)" != complete ]]; do
  write_status waiting_for_failed_reruns \
    "official eval starts after both full baselines and failed-case reruns"
  sleep "$POLL_SECONDS"
done

write_status exporting_predictions "freezing final merged 300-case predictions"
if ! python3 -S "$EXPORTER" \
  --master-select "$MASTER_SELECT" \
  --output-root "$PREDICTIONS_ROOT" \
  --gpt-base-root "$GPT_BASE_ROOT" \
  --gpt-rerun-root "$GPT_RERUN_ROOT" \
  --qwen-base-root "$QWEN_BASE_ROOT" \
  --qwen-rerun-root "$QWEN_RERUN_ROOT" >> "$LOG" 2>&1; then
  write_status blocked "final prediction export failed; see $LOG"
  python3 -S "$RESULTS_UPDATER" >> "$LOG" 2>&1 || true
  exit 1
fi

while true; do
  if [[ -e "$EVAL_ROOT/OFFICIAL_TERMINAL" ]]; then
    if [[ -e "$EVAL_ROOT/OFFICIAL_COMPLETE" ]]; then
      write_status complete "600/600 official binary evaluations complete"
    else
      write_status complete_with_eval_errors \
        "official attempts terminal; inspect eval_error rows in summary"
    fi
    python3 -S "$RESULTS_UPDATER" >> "$LOG" 2>&1 || true
    exit 0
  fi
  docker_socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  if [[ -z "$docker_socket" ]]; then
    write_status waiting_for_dind "DinD socket unavailable"
    sleep "$RETRY_SECONDS"
    continue
  fi
  write_status evaluating \
    "official SWE-bench TestSpec/eval/grading via BuildKit transport workers=$WORKERS"
  python3 -S "$EVALUATOR" \
    --master-select "$MASTER_SELECT" \
    --predictions-root "$PREDICTIONS_ROOT" \
    --output-root "$EVAL_ROOT" \
    --image-manifest "$IMAGE_MANIFEST" \
    --image-root "$IMAGE_ROOT" \
    --dataset-json "$DATASET_JSON" \
    --python "$HARNESS_PYTHON" \
    --docker-host "unix://$docker_socket" \
    --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" \
    --workers "$WORKERS" --timeout 1800 --max-eval-attempts 3 \
    >> "$LOG" 2>&1
  rc=$?
  if [[ -e "$EVAL_ROOT/OFFICIAL_TERMINAL" ]]; then
    continue
  fi
  write_status retrying "evaluator exited rc=$rc; retry in ${RETRY_SECONDS}s"
  sleep "$RETRY_SECONDS"
done
