#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
PAIR=/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915
TASKS=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b/frozen/test_unresolved.json
MODEL=gptoss20b-paired-l1-agentracer-test106
EVAL="$PAIR/l1_agentracer/official_eval"
PRED="$EVAL/predictions"
OUT="$EVAL/evaluation"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
HARNESS="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
RUNTIME_LOCK=/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock
PID_FILE="$EVAL/supervisor.pid"
EVALUATOR_PID_FILE="$EVAL/evaluator.pid"
STATUS="$EVAL/supervisor.status"

mkdir -p "$EVAL" "$OUT"
exec 9>"$EVAL/supervisor.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$PID_FILE"
trap 'rm -f "$PID_FILE"; exit 0' TERM INT
trap 'rm -f "$PID_FILE"' EXIT

pid_alive() {
  local pid
  pid="$(cat "$1" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

write_status() {
  local state="$1" note="$2" temporary="$STATUS.tmp.$$"
  {
    printf 'updated_at=%s\nstate=%s\nsupervisor_pid=%s\n' "$(date -Is)" "$state" "$$"
    printf 'evaluator_pid=%s\nnote=%s\n' \
      "$(cat "$EVALUATOR_PID_FILE" 2>/dev/null || printf none)" "$note"
  } > "$temporary"
  mv "$temporary" "$STATUS"
}

start_and_wait() {
  local socket evaluator_pid
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  if [[ -z "$socket" ]]; then
    write_status waiting_for_dind "DinD socket is unavailable"
    return 1
  fi
  env \
    MICA_SKIP_PER_CASE_BUILDER_PRUNE=1 \
    MICA_DIND_RUNTIME_LOCK="$RUNTIME_LOCK" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=true \
    ionice -c3 nice -n 10 "$PY" "$CODE/scripts/run_yingboyun_comparison_official_eval.py" \
      --master-select "$TASKS" \
      --predictions-root "$PRED" \
      --model "$MODEL" \
      --output-root "$OUT" \
      --image-manifest "$CODE/data/swebench_lite_image_manifest.tsv" \
      --image-root /root/data/swebench_lite_official_images \
      --dataset-json "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --python "$HARNESS" \
      --docker-host "unix://$socket" \
      --transport buildkit \
      --buildkit-worker "$CODE/scripts/run_yingboyun_lite_buildkit_case.py" \
      --workers 1 --timeout 1800 --max-eval-attempts 3 --retry-seconds 30 \
      >> "$EVAL/evaluator.log" 2>&1 &
  evaluator_pid=$!
  printf '%s\n' "$evaluator_pid" > "$EVALUATOR_PID_FILE"
  write_status running "CPU official TestSpec evaluation is active"
  wait "$evaluator_pid" || true
}

# Adopt the already-running evaluator used for the initial launch.
while pid_alive "$EVALUATOR_PID_FILE"; do
  write_status running "Watching the active CPU official evaluator"
  sleep 30
done

while [[ ! -e "$OUT/OFFICIAL_COMPLETE" ]]; do
  if [[ -e "$OUT/OFFICIAL_TERMINAL" ]]; then
    write_status terminal_with_eval_error \
      "All cases are terminal but at least one evaluator error needs audit"
    exit 5
  fi
  write_status restarting "Evaluator stopped before terminal completion; resuming"
  start_and_wait || sleep 30
done

write_status complete "All 106 cases have binary official outcomes"
