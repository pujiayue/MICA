#!/usr/bin/env bash
set -uo pipefail

# Required environment: SELECT, PREDICTIONS_ROOT, OUTPUT_ROOT, MODELS (comma
# separated).  The supervisor is deliberately model-agnostic so every new
# L1/L2/L3 pair uses the identical official TestSpec/BuildKit protocol.
CODE="${CODE:-/root/MICA/code_ready}"
SELECT="${SELECT:?SELECT is required}"
PREDICTIONS_ROOT="${PREDICTIONS_ROOT:?PREDICTIONS_ROOT is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
MODELS="${MODELS:?MODELS is required}"
PY="${PY:-/root/data/mica_runtime/venvs/mica-root/bin/python}"
HARNESS="${HARNESS:-$CODE/integrations/openhands-benchmarks/.venv/bin/python}"
RUNTIME_LOCK="${RUNTIME_LOCK:-/root/data/mica_experiments/swebench_lite_prebuild/baseline-docker-runtime.lock}"
PID_FILE="$OUTPUT_ROOT/supervisor.pid"
STATUS="$OUTPUT_ROOT/supervisor.status"
mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/supervisor.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"
trap 'rm -f "$PID_FILE"; exit 0' TERM INT
trap 'rm -f "$PID_FILE"' EXIT

IFS=, read -r -a model_args <<<"$MODELS"
write_status() {
  local state=$1 note=$2 tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\nmodels=%s\nnote=%s\n' \
    "$(date -Is)" "$state" "$$" "$MODELS" "$note" >"$tmp"
  mv -f "$tmp" "$STATUS"
}

reopen_eval_errors() {
  /usr/bin/python3 -S - "$OUTPUT_ROOT" "$MODELS" <<'PY'
import json, os, shutil, sys, time
from pathlib import Path
root=Path(sys.argv[1]); models=sys.argv[2].split(',')
stamp=time.strftime('%Y%m%dT%H%M%S%z')
reopened=0
for model in models:
    mroot=root/'models'/model
    for path in (mroot/'status').glob('*.json'):
        try: row=json.loads(path.read_text())
        except Exception: continue
        if row.get('status') != 'eval_error': continue
        case=path.stem; archive=mroot/'eval_error_archive'/stamp/case
        archive.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,archive/'status.json')
        attempt=mroot/'attempts'/f'{case}.count'
        if attempt.is_file():
            shutil.copy2(attempt,archive/'attempt.count'); attempt.unlink()
        path.unlink(); reopened+=1
for marker in ('OFFICIAL_TERMINAL','OFFICIAL_COMPLETE'):
    (root/marker).unlink(missing_ok=True)
print(reopened)
PY
}

while [[ ! -e "$OUTPUT_ROOT/OFFICIAL_COMPLETE" ]]; do
  # A manually adjudicated infrastructure error must remain visible and must
  # not be reopened by the automatic eval-error retry loop. This marker is
  # scoped to one evaluation group and survives a supervisor restart.
  if [[ -e "$OUTPUT_ROOT/PAUSE_AUTO_RETRY" ]]; then
    write_status paused_for_review "automatic eval retries paused; see PAUSE_AUTO_RETRY"
    sleep 60
    continue
  fi
  socket="$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)"
  if [[ -z "$socket" ]]; then
    write_status waiting_for_dind "DinD socket unavailable; automatic resume remains armed"
    sleep 30
    continue
  fi
  if [[ -e "$OUTPUT_ROOT/OFFICIAL_TERMINAL" ]]; then
    reopened="$(reopen_eval_errors)"
    if [[ "$reopened" == 0 ]]; then
      write_status waiting_for_binary "Terminal marker present without reopenable eval_error"
      sleep 60
      continue
    fi
    write_status retrying_eval_errors "reopened=$reopened"
  fi
  args=()
  for model in "${model_args[@]}"; do args+=(--model "$model"); done
  write_status running "official TestSpec evaluation active"
  env MICA_SKIP_PER_CASE_BUILDER_PRUNE=1 MICA_DIND_RUNTIME_LOCK="$RUNTIME_LOCK" \
    MICA_DIND_INTERCASE_YIELD_SECONDS="${MICA_DIND_INTERCASE_YIELD_SECONDS:-90}" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=true \
    ionice -c3 nice -n 10 "$PY" "$CODE/scripts/run_yingboyun_comparison_official_eval.py" \
      --master-select "$SELECT" --predictions-root "$PREDICTIONS_ROOT" \
      "${args[@]}" --output-root "$OUTPUT_ROOT" \
      --image-manifest "$CODE/data/swebench_lite_image_manifest.tsv" \
      --image-root /root/data/swebench_lite_official_images \
      --dataset-json "$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json" \
      --python "$HARNESS" --docker-host "unix://$socket" --transport buildkit \
      --buildkit-worker "$CODE/scripts/run_yingboyun_lite_buildkit_case.py" \
      --workers 1 --model-workers "${EVAL_MODEL_WORKERS:-2}" \
      --timeout 1800 --max-eval-attempts 3 --retry-seconds 30 \
      >>"$OUTPUT_ROOT/evaluator.log" 2>&1 || true
  sleep 15
done
write_status complete "all cases have binary official outcomes"
