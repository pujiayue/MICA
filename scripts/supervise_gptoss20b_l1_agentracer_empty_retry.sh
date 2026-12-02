#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_gptoss20b_paired_feedback_20260915
ATTEMPT="$BASE/l1_agentracer_empty_patch_retry/attempt1"
TASKS=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b/frozen/test_unresolved.json
MODEL=gptoss20b-paired-l1-agentracer-test106
MERGER="$CODE/scripts/merge_gptoss20b_l1_agentracer_empty_retry.py"
EXPORTER="$CODE/scripts/export_latest_rewind_predictions.py"
EVAL_SUPERVISOR="$CODE/scripts/supervise_gptoss20b_paired_l1_agentracer_official_eval.sh"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
STATUS="$ATTEMPT/supervisor.status"
PID_FILE="$ATTEMPT/supervisor.pid"

mkdir -p "$ATTEMPT"
exec 9>"$ATTEMPT/supervisor.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$PID_FILE"
trap 'rm -f "$PID_FILE"; exit 0' TERM INT
trap 'rm -f "$PID_FILE"' EXIT

write_status() {
  local state="$1" note="$2" temporary="$STATUS.tmp.$$"
  {
    printf 'updated_at=%s\nstate=%s\nsupervisor_pid=%s\n' "$(date -Is)" "$state" "$$"
    printf 'note=%s\n' "$note"
  } > "$temporary"
  mv "$temporary" "$STATUS"
}

while ! /usr/bin/python3 "$MERGER" > "$ATTEMPT/.merge_attempt.log" 2>&1; do
  write_status running "Waiting for both disjoint empty-patch retry lanes"
  sleep 60
done
mv "$ATTEMPT/.merge_attempt.log" "$ATTEMPT/merged/merge.log"

EVAL="$BASE/l1_agentracer/official_eval"
PRED="$EVAL/predictions/$MODEL"
mkdir -p "$PRED" "$EVAL/evaluation"
write_status exporting "Exporting the merged 106-case retry ledger"
env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  LITELLM_LOCAL_MODEL_COST_MAP=true \
  "$PY" "$EXPORTER" \
    --results "$ATTEMPT/merged/generation/results.jsonl" \
    --task-ids "$TASKS" \
    --output "$PRED/predictions.jsonl" \
    --manifest "$PRED/provenance.jsonl" \
    --model-name "$MODEL" --require-nonempty-patches \
    > "$EVAL/export.log" 2>&1 || {
      write_status export_failed "Merged result export failed closed"
      exit 3
    }

empty_count="$(/usr/bin/python3 - "$PRED/predictions.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
assert len(rows) == 106 and len({row["instance_id"] for row in rows}) == 106
print(sum(not str(row.get("model_patch") or "").strip() for row in rows))
PY
)"
if (( empty_count > 0 )); then
  write_status remaining_empty_patches \
    "Retry completed but $empty_count cases still have empty patches; official eval remains paused"
  exit 4
fi

write_status launching_official_eval \
  "All 106 frozen predictions are non-empty; handing off to CPU official eval"
nohup setsid bash "$EVAL_SUPERVISOR" >> "$EVAL/supervisor.log" 2>&1 </dev/null &
sleep 3
write_status handed_off "CPU official eval supervisor started"
