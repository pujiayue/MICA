#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/root/MICA/code_ready}"
ROOT="${ROOT:-/root/data/mica_experiments/yingboyun_qwen35_4b_mica_single_gpu}"
QWEN_ROOT="/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_4b"
QWEN_EVAL="$QWEN_ROOT/official_eval/evaluation"
SKILLS_ROOT="$ROOT/skills_training"
SKILLS_SUPERVISOR="$CODE/scripts/supervise_yingboyun_lite_skills_training.sh"
LAYERS_ROOT="$ROOT/formal_layers"
LAYERS_SUPERVISOR="$CODE/scripts/supervise_yingboyun_qwen35_4b_formal_layers.sh"
OFFICIAL_ROOT="/root/data/mica_experiments/yingboyun_lite_official_eval"
TERMINAL_HISTORY_ROOT="/root/data/mica_experiments/qwen35_4b_swe_lite_failed_rerun/baseline/qwen35-4b-swe-lite-failed-rerun-after-full300-base-seed20260727"
RESULTS_UPDATER="$CODE/scripts/update_yingboyun_experiment_results_latest.py"
STATUS="$ROOT/supervisor.status"
LOG="$ROOT/supervisor.log"
PID_FILE="$ROOT/supervisor.pid"
LOCK_FILE="$ROOT/supervisor.lock"
POLL_SECONDS="${POLL_SECONDS:-60}"
PARALLEL_QWEN_EVAL="${PARALLEL_QWEN_EVAL:-0}"
FOUR_GPU_LAYOUT="${FOUR_GPU_LAYOUT:-0}"
RETRY_STALE_BLOCKED="${RETRY_STALE_BLOCKED:-0}"
DUAL_GPU_SKILLS="${DUAL_GPU_SKILLS:-1}"
STALE_BLOCKED_RETRY_USED=0
CURRENT_PHASE=waiting_for_qwen_comparison_gate

# Refuse direct and watchdog-triggered restarts of the retired algorithm.
OLD_LAYERS_MARKER="$LAYERS_ROOT/OLD_L1-L3.json"
if [[ -e "$OLD_LAYERS_MARKER" ]]; then
  mkdir -p "$ROOT"
  printf 'updated_at=%s\nstate=stopped_old\npid=%s\nphase=old_L1-L3\nnote=restart refused because immutable old_L1-L3 marker exists\nlog=%s\n' \
    "$(date -Is)" "$$" "$LOG" >"$STATUS.tmp.$$"
  mv -f "$STATUS.tmp.$$" "$STATUS"
  exit 0
fi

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

launch_skills_lane() {
  local lane="$1" gpu="$2" act_port="$3" attention_port="$4" hidden_port="$5"
  local lane_root="$SKILLS_ROOT/parallel/lane${lane}"
  mkdir -p "$lane_root"
  env MODEL_SEQUENCE=qwen35_4b ROOT="$lane_root" \
    ARTIFACT_BASE="$SKILLS_ROOT/artifacts" \
    FOUR_GPU_LAYOUT=0 OFFICIAL_ROOT="$OFFICIAL_ROOT" \
    TERMINAL_HISTORY_ROOT="$TERMINAL_HISTORY_ROOT" \
    ACT_GPU="$gpu" ATTENTION_GPU="$gpu" HIDDEN_GPU="$gpu" \
    ACT_PORT="$act_port" ATTENTION_PORT="$attention_port" HIDDEN_PORT="$hidden_port" \
    ACT_GPU_MEMORY_UTILIZATION=0.40 HOOK_GPU_MEMORY_UTILIZATION=0.27 \
    PREFETCH_NEXT_IMAGE=1 ADOPT_HEALTHY_MODEL_STACK=1 \
    SKIP_ORDINARY_REMAINING=1 SKIP_PREPARE_EXISTING=1 WORKER_ONLY=1 \
    LANE_INDEX="$lane" LANE_COUNT=2 \
    SUPERVISOR_LOCK_FILE="$lane_root/supervisor.lock" \
    "$SKILLS_SUPERVISOR" >>"$lane_root/controller.log" 2>&1 &
  printf '%s\n' "$!" >"$lane_root/controller.child.pid"
}

run_dual_gpu_skills() {
  local all_complete state pid lane pending=0 gt=0 success=0 failed=0 note retries retry_file
  CURRENT_PHASE=qwen35_4b_train150_skills_parallel
  while true; do
    all_complete=1
    for lane in 0 1; do
      local lane_root="$SKILLS_ROOT/parallel/lane${lane}"
      state="$(sed -n 's/^state=//p' "$lane_root/supervisor.status" 2>/dev/null | head -1)"
      pid="$(cat "$lane_root/supervisor.pid" 2>/dev/null || true)"
      if [[ "$state" == blocked ]]; then
        note="$(sed -n 's/^note=//p' "$lane_root/supervisor.status" 2>/dev/null | head -1)"
        case "$note" in
          *"service failed to become healthy"*|*"HookLLM failed"*|*"probe smoke test failed"*)
            retry_file="$lane_root/transient_startup_retries.count"
            retries="$(cat "$retry_file" 2>/dev/null || printf '0')"
            [[ "$retries" =~ ^[0-9]+$ ]] || retries=0
            if (( retries < 3 )); then
              retries=$((retries + 1))
              printf '%s\n' "$retries" >"$retry_file"
              mv -f "$lane_root/supervisor.status" \
                "$lane_root/supervisor.status.transient_startup_${retries}"
              write_status retrying \
                "auto-retrying transient lane${lane} model-stack failure ${retries}/3: $note"
              state=retrying
            else
              CURRENT_PHASE=blocked
              write_status blocked \
                "Qwen skills lane${lane} exhausted transient startup retries: $note"
              return 1
            fi
            ;;
          *)
            CURRENT_PHASE=blocked
            write_status blocked "Qwen skills lane${lane} is blocked: $note"
            return 1
            ;;
        esac
      fi
      if [[ "$state" != complete ]]; then
        all_complete=0
        if ! pid_alive "$pid"; then
          if [[ "$lane" == 0 ]]; then
            launch_skills_lane 0 0 8000 8011 8012
          else
            launch_skills_lane 1 1 8200 8211 8212
          fi
        fi
      fi
    done
    pending="$(python3 - "$SKILLS_ROOT/artifacts/qwen35_4b/swe_lite/work/training_state.json" <<'PY' 2>/dev/null || echo '?'
import json,sys
s=json.load(open(sys.argv[1])); print(len(s.get('pending') or []))
PY
)"
    gt="$(python3 - "$SKILLS_ROOT/artifacts/qwen35_4b/swe_lite/work/training_state.json" <<'PY' 2>/dev/null || echo '?'
import json,sys
s=json.load(open(sys.argv[1])); print(len(s.get('ground_truth_eligible') or [])+len(s.get('retryable_ground_truth') or []))
PY
)"
    success="$(python3 - "$SKILLS_ROOT/artifacts/qwen35_4b/swe_lite/work/training_state.json" <<'PY' 2>/dev/null || echo '?'
import json,sys
s=json.load(open(sys.argv[1])); print(len(s.get('successful') or []))
PY
)"
    failed="$(python3 - "$SKILLS_ROOT/artifacts/qwen35_4b/swe_lite/work/training_state.json" <<'PY' 2>/dev/null || echo '?'
import json,sys
s=json.load(open(sys.argv[1])); print(len(s.get('final_failed') or []))
PY
)"
    write_status running \
      "two deterministic GT lanes; pending=$pending gt_eligible=$gt successful=$success final_failed=$failed"
    [[ "$all_complete" == 1 ]] && return 0
    sleep 30
  done
}

while ! qwen_comparison_complete; do
  CURRENT_PHASE=waiting_for_qwen_comparison_gate
  write_status waiting "requires three methods x 75 official binary outcomes"
  sleep "$POLL_SECONDS"
done
CURRENT_PHASE=qwen35_4b_train150_skills
write_status running "verified completed Qwen comparison gate; starting skills chain"

if [[ "$DUAL_GPU_SKILLS" == 1 ]]; then
  run_dual_gpu_skills || exit 1
  CURRENT_PHASE=qwen35_4b_train150_skills_finalize
  write_status running \
    "both GT shards exhausted; coordinator is running one canonical backfill/audit/freeze"
fi

while true; do
  skills_state="$(sed -n 's/^state=//p' "$SKILLS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$skills_state" == complete ]] && break
  if [[ "$skills_state" == blocked ]]; then
    if [[ "$RETRY_STALE_BLOCKED" == 1 && "$STALE_BLOCKED_RETRY_USED" == 0 ]]; then
      STALE_BLOCKED_RETRY_USED=1
      write_status retrying "retrying one stale skills block after an audited repair"
    else
      CURRENT_PHASE=blocked; write_status blocked "Qwen3.5-4B skills supervisor is blocked"; exit 1
    fi
  fi
  CURRENT_PHASE=qwen35_4b_train150_skills
  write_status running "Qwen3.5-4B direct-GT skills finalization; train150/test150 overlap=0"
  env MODEL_SEQUENCE=qwen35_4b ROOT="$SKILLS_ROOT" FOUR_GPU_LAYOUT=0 \
    ARTIFACT_BASE="$SKILLS_ROOT/artifacts" SKIP_PREPARE_EXISTING=1 \
    OFFICIAL_ROOT="$OFFICIAL_ROOT" TERMINAL_HISTORY_ROOT="$TERMINAL_HISTORY_ROOT" \
    ACT_GPU=0 ATTENTION_GPU=0 HIDDEN_GPU=0 \
    ACT_GPU_MEMORY_UTILIZATION=0.40 HOOK_GPU_MEMORY_UTILIZATION=0.27 \
    PREFETCH_NEXT_IMAGE=1 ADOPT_HEALTHY_MODEL_STACK=1 \
    SKIP_ORDINARY_REMAINING=1 \
    SUPERVISOR_LOCK_FILE="$SKILLS_ROOT/supervisor.v2.lock" \
    "$SKILLS_SUPERVISOR" >>"$LOG" 2>&1
  rc=$?
  skills_state="$(sed -n 's/^state=//p' "$SKILLS_ROOT/supervisor.status" 2>/dev/null | head -1)"
  [[ "$skills_state" == complete ]] && break
  [[ "$skills_state" == blocked ]] && {
    CURRENT_PHASE=blocked; write_status blocked "Qwen3.5-4B skills supervisor is blocked"; exit 1;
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
  env ROOT="$LAYERS_ROOT" TRAIN_ROOT="$SKILLS_ROOT/artifacts/qwen35_4b" FOUR_GPU_LAYOUT=0 \
    ACT_GPU=0 ATTENTION_GPU=1 HIDDEN_GPU=1 \
    ACT_GPU_MEMORY_UTILIZATION=0.40 HOOK_GPU_MEMORY_UTILIZATION=0.27 \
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
  write_status complete "Qwen comparisons, Qwen3.5-4B skills, formal L1-L3, and official eval are complete"
else
  write_status complete "Qwen3.5-4B skills and formal L1-L3 are complete; Qwen comparison official eval continues independently"
fi
python3 -S "$RESULTS_UPDATER" >>"$LOG" 2>&1 || true
exit 0
