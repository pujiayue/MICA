#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_gptoss20b_skills_then_layers}"
QWEN_ROOT="/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b"
QWEN_EVAL="$QWEN_ROOT/official_eval/evaluation"
SKILLS_ROOT="/root/data/mica_experiments/yingboyun_lite_skills_training"
SKILLS_SUPERVISOR="$CODE/scripts/supervise_yingboyun_lite_skills_training.sh"
LAYERS_ROOT="/root/data/mica_experiments/yingboyun_gptoss20b_formal_layers"
LAYERS_SUPERVISOR="$CODE/scripts/supervise_yingboyun_gptoss_formal_layers.sh"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"
STATUS="$ROOT/supervisor.status"
LOG="$ROOT/supervisor.log"
PID_FILE="$ROOT/supervisor.pid"
LOCK_FILE="$ROOT/supervisor.lock"
POLL_SECONDS="${POLL_SECONDS:-60}"
PARALLEL_QWEN_EVAL="${PARALLEL_QWEN_EVAL:-0}"
FOUR_GPU_LAYOUT="${FOUR_GPU_LAYOUT:-0}"
RETRY_STALE_BLOCKED="${RETRY_STALE_BLOCKED:-0}"
STALE_BLOCKED_RETRY_USED=0
CURRENT_PHASE=waiting_for_qwen_comparison

mkdir -p "$ROOT"
exec 9>"$LOCK_FILE"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT
trap 'CURRENT_PHASE=stopped; write_status stopped "termination requested"; exit 0' TERM INT

write_status() {
  local state="$1" note="${2:-}" tmp="$STATUS.tmp.$$"
  printf 'updated_at=%s\nstate=%s\npid=%s\nphase=%s\nnote=%s\nlog=%s\n' \
    "$(date -Is)" "$state" "$$" "$CURRENT_PHASE" "$note" "$LOG" >"$tmp"
  mv -f "$tmp" "$STATUS"
}

pid_alive() { [[ "${1:-}" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null; }

qwen_comparison_complete() {
  [[ -e "$QWEN_EVAL/OFFICIAL_COMPLETE" && -s "$QWEN_EVAL/summary.json" ]] || return 1
  python3 - "$QWEN_EVAL/summary.json" <<'PY' >/dev/null 2>&1
import json,sys
s=json.load(open(sys.argv[1])); models=s.get("models") or {}
assert s.get("all_binary") is True and s.get("all_terminal") is True
assert len(models)==3
for row in models.values():
 assert row.get("resolved",0)+row.get("unresolved",0)==75
 assert row.get("eval_error",0)==0 and row.get("pending",0)==0
PY
}

stop_pid_file() {
  local file="$1" expected="$2" pid cmd pgid
  pid="$(cat "$file" 2>/dev/null || true)"
  pid_alive "$pid" || return 0
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *"$expected"* ]] || {
    printf '[%s] refusing unexpected pid=%s cmd=%s\n' "$(date -Is)" "$pid" "$cmd" >>"$LOG"
    return 1
  }
  pgid="$(ps -p "$pid" -o pgid= | tr -d ' ')"
  if [[ "$pgid" == "$pid" ]]; then
    kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi
  for _ in $(seq 1 60); do pid_alive "$pid" || break; sleep 2; done
  pid_alive "$pid" && kill -KILL "$pid" 2>/dev/null || true
}

retire_qwen_stack() {
  CURRENT_PHASE=retiring_qwen_comparison_stack
  write_status running "official Qwen comparison is complete; releasing both GPUs"
  stop_pid_file "$QWEN_ROOT/runtime/watchdog.pid" watch_yingboyun_qwen35_4b_comparisons.sh || return 1
  stop_pid_file "$QWEN_ROOT/runtime/services/gpu0/vllm.pid" '/root/data/models/Qwen3.5-4B' || return 1
  stop_pid_file "$QWEN_ROOT/runtime/services/gpu1/vllm.pid" '/root/data/models/Qwen3.5-4B' || return 1
  return 0
}

if [[ "$PARALLEL_QWEN_EVAL" == 1 ]]; then
  CURRENT_PHASE=gptoss_train150_skills
  write_status running "authorized parallel start: CPU Qwen official eval continues independently"
else
  while ! qwen_comparison_complete; do
    CURRENT_PHASE=waiting_for_qwen_comparison
    write_status waiting "requires three methods x 75 official binary outcomes"
    sleep "$POLL_SECONDS"
  done

  retire_qwen_stack || {
    CURRENT_PHASE=blocked
    write_status blocked "could not safely retire Qwen comparison stack"
    exit 1
  }
fi

while true; do
  skills_state="$(sed -n 's/^state=//p' "$SKILLS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$skills_state" == complete ]] && break
  if [[ "$skills_state" == blocked ]]; then
    if [[ "$RETRY_STALE_BLOCKED" == 1 && "$STALE_BLOCKED_RETRY_USED" == 0 ]]; then
      STALE_BLOCKED_RETRY_USED=1
      write_status retrying "retrying one stale skills block after an audited repair"
    else
      CURRENT_PHASE=blocked; write_status blocked "GPTOSS skills supervisor is blocked"; exit 1
    fi
  fi
  CURRENT_PHASE=gptoss_train150_skills
  write_status running "GPTOSS direct-hook skills training; layout=four_gpu:${FOUR_GPU_LAYOUT}; train150/test150 overlap=0"
  env MODEL_SEQUENCE=gptoss20b ROOT="$SKILLS_ROOT" FOUR_GPU_LAYOUT="$FOUR_GPU_LAYOUT" \
    PREFETCH_NEXT_IMAGE=1 ADOPT_HEALTHY_MODEL_STACK=1 \
    SUPERVISOR_LOCK_FILE="$SKILLS_ROOT/supervisor.v2.lock" \
    "$SKILLS_SUPERVISOR" >>"$LOG" 2>&1
  rc=$?
  skills_state="$(sed -n 's/^state=//p' "$SKILLS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$skills_state" == complete ]] && break
  [[ "$skills_state" == blocked ]] && {
    CURRENT_PHASE=blocked; write_status blocked "GPTOSS skills supervisor is blocked"; exit 1;
  }
  write_status retrying "skills supervisor exited rc=$rc; resuming from durable ledger"
  sleep "$POLL_SECONDS"
done

python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true

while true; do
  layer_state="$(sed -n 's/^state=//p' "$LAYERS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$layer_state" == complete ]] && break
  [[ "$layer_state" == blocked ]] && {
    CURRENT_PHASE=blocked; write_status blocked "formal L1-L3 supervisor is blocked"; exit 1;
  }
  CURRENT_PHASE=formal_l1_l2_l3
  write_status running "running corrected formal methods and official evaluations"
  env ROOT="$LAYERS_ROOT" TRAIN_ROOT="$SKILLS_ROOT/artifacts/gptoss20b" FOUR_GPU_LAYOUT="$FOUR_GPU_LAYOUT" \
    "$LAYERS_SUPERVISOR" >>"$LOG" 2>&1
  rc=$?
  layer_state="$(sed -n 's/^state=//p' "$LAYERS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$layer_state" == complete ]] && break
  [[ "$layer_state" == blocked ]] && {
    CURRENT_PHASE=blocked; write_status blocked "formal L1-L3 supervisor is blocked"; exit 1;
  }
  write_status retrying "formal supervisor exited rc=$rc; resuming from durable ledgers"
  sleep "$POLL_SECONDS"
done

CURRENT_PHASE=complete
if qwen_comparison_complete; then
  write_status complete "Qwen comparisons, GPTOSS skills, formal L1-L3, and official eval are complete"
else
  write_status complete "GPTOSS skills and formal L1-L3 are complete; Qwen comparison official eval continues independently"
fi
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
exit 0
