#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
BASE=/root/data/mica_experiments/yingboyun_gptoss20b_new_mica_20260917
QROOT=/root/data/mica_experiments/qwen35_9b_swe_lite_full300/current
QCMP=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b
QPRED="$QCMP/official_eval/predictions"
QAT_PRED="$QPRED/qwen35-9b-agenttracer-v2-test90/predictions.jsonl"
QJ_PRED="$QPRED/qwen35-9b-llm-as-judge-test90/predictions.jsonl"
GCMP=/root/data/mica_experiments/yingboyun_lite_comparison_methods/gptoss20b
TASKS="$GCMP/frozen/test_unresolved.json"
STACK="$BASE/runtime_stack"
SERVICE_SCRIPT="$CODE/scripts/supervise_yingboyun_gptoss_services.sh"
L1_LAUNCHER="$CODE/scripts/launch_gptoss20b_new_l1_arms.sh"
ONLINE_LAUNCHER="$CODE/scripts/launch_gptoss20b_new_online_arms.sh"
EXPORTER="$CODE/scripts/export_latest_rewind_predictions.py"
EVALUATOR="$CODE/scripts/run_yingboyun_comparison_official_eval.py"
BUILDKIT_WORKER="$CODE/scripts/run_yingboyun_lite_buildkit_case.py"
IMAGE_MANIFEST="$CODE/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT=/root/data/swebench_lite_official_images
DATASET_JSON="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
PY=/root/data/mica_runtime/venvs/mica-root/bin/python
PY_SYS=/usr/bin/python3
HARNESS_PY="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
STATUS="$BASE/supervisor.status"
LOG="$BASE/supervisor.log"
PID_FILE="$BASE/supervisor.pid"
LOCK=/root/.cache/mica/gptoss20b_new_mica_queue.lock
STALL_WATCHDOG_LOG="$BASE/stall_watchdog.log"
# Act agents occasionally issue an unscoped `pytest -q` over an entire
# repository.  Such a child can consume CPU for tens of minutes while both
# model GPUs receive no requests.  This is an operational stall guard only;
# official TestSpec evaluation keeps its independent 1800-second timeout.
MAX_MANAGED_TEST_SECONDS="${MICA_MAX_MANAGED_TEST_SECONDS:-900}"
MAX_L2_LOG_IDLE_SECONDS="${MICA_MAX_L2_LOG_IDLE_SECONDS:-180}"
GPU0_IDLE_SAMPLES_FILE="$BASE/runtime/gpu0-idle-samples"

mkdir -p "$BASE" "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT
trap 'exit 0' TERM INT

pid_alive() {
  local file=$1 pid
  [[ -s "$file" ]] || return 1
  pid=$(<"$file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

is_descendant_of() {
  local child=$1 ancestor=$2 parent depth=0
  while [[ "$child" =~ ^[0-9]+$ ]] && (( child > 1 && depth < 64 )); do
    [[ "$child" == "$ancestor" ]] && return 0
    parent=$(ps -p "$child" -o ppid= 2>/dev/null | tr -d ' ')
    [[ "$parent" =~ ^[0-9]+$ ]] || break
    child=$parent
    ((depth += 1))
  done
  return 1
}

is_managed_l1_descendant() {
  local candidate=$1 file worker
  for file in \
    "$BASE/l1_agentracer/worker.pid" "$BASE/l1_llm_judge/worker.pid" \
    "$BASE/new_l2_agentracer/worker.pid" "$BASE/new_l2_llm_judge/worker.pid"; do
    worker=$(cat "$file" 2>/dev/null || true)
    [[ "$worker" =~ ^[0-9]+$ ]] || continue
    is_descendant_of "$candidate" "$worker" && return 0
  done
  return 1
}

generation_count() {
  "$PY_SYS" -S - "$1" <<'PY' 2>/dev/null
import json, sys
from pathlib import Path
latest={}; path=Path(sys.argv[1])
if path.is_file():
  for line in path.read_text(errors="replace").splitlines():
    try: row=json.loads(line)
    except (json.JSONDecodeError,TypeError): continue
    if row.get("task_id"): latest[str(row["task_id"])]=row
print(sum(row.get("generation_complete") is True for row in latest.values()))
PY
}

terminate_overlong_managed_tests() {
  local pid elapsed args pgid
  [[ "$MAX_MANAGED_TEST_SECONDS" =~ ^[1-9][0-9]*$ ]] || return 0
  while read -r pid elapsed args; do
    [[ "$pid" =~ ^[0-9]+$ && "$elapsed" =~ ^[0-9]+$ ]] || continue
    (( elapsed > MAX_MANAGED_TEST_SECONDS )) || continue
    case "$args" in
      *'/pytest '*|*' -m pytest '*) ;;
      *) continue ;;
    esac
    is_managed_l1_descendant "$pid" || continue
    pgid=$(ps -p "$pid" -o pgid= 2>/dev/null | tr -d ' ')
    {
      printf '[%s] terminating overlong managed test pid=%s elapsed_s=%s pgid=%s command=%s\n' \
        "$(date -Is)" "$pid" "$elapsed" "${pgid:-unknown}" "$args"
    } >>"$STALL_WATCHDOG_LOG"
    if [[ "$pgid" =~ ^[0-9]+$ && "$pgid" == "$pid" ]]; then
      kill -TERM -- "-$pgid" 2>/dev/null || true
    else
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done < <(ps -eo pid=,etimes=,args= 2>/dev/null)
}

has_nonidle_descendant() {
  local parent=$1 child command
  for child in $(pgrep -P "$parent" 2>/dev/null || true); do
    command=$(ps -p "$child" -o args= 2>/dev/null || true)
    if [[ "$command" != "/usr/bin/bash -i" && "$command" != "bash -i" ]]; then
      return 0
    fi
    has_nonidle_descendant "$child" && return 0
  done
  return 1
}

terminate_exact_tree() {
  local parent=$1 child
  for child in $(pgrep -P "$parent" 2>/dev/null || true); do
    terminate_exact_tree "$child"
  done
  kill -TERM "$parent" 2>/dev/null || true
}

restart_stalled_online_workers() {
  local arm pid_file log pid now modified idle gpu_idle_samples
  gpu_idle_samples=$(cat "$GPU0_IDLE_SAMPLES_FILE" 2>/dev/null || printf 0)
  [[ "$gpu_idle_samples" =~ ^[0-9]+$ ]] || gpu_idle_samples=0
  # Three one-minute zero-utilization samples are required. A single nvidia-smi
  # snapshot commonly lands between decoding or MI-probe bursts.
  (( gpu_idle_samples >= 3 )) || return 0
  now=$(date +%s)
  for arm in new_l2_agentracer new_l2_llm_judge; do
    pid_file="$BASE/$arm/worker.pid"
    log="$BASE/$arm/worker.log"
    pid=$(cat "$pid_file" 2>/dev/null || true)
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || continue
    modified=$(stat -c %Y "$log" 2>/dev/null || printf '%s' "$now")
    idle=$((now - modified))
    (( idle >= MAX_L2_LOG_IDLE_SECONDS )) || continue
    # A long target test, OCI extraction, or image operation is legitimate CPU
    # work. Only recycle a worker whose sole descendants are orphaned idle PTYs.
    has_nonidle_descendant "$pid" && continue
    printf '[%s] restarting stalled %s pid=%s log_idle_s=%s\n' \
      "$(date -Is)" "$arm" "$pid" "$idle" >>"$STALL_WATCHDOG_LOG"
    terminate_exact_tree "$pid"
    rm -f "$pid_file"
  done
}

record_gpu0_idle_sample() {
  local util count tmp
  util=$(nvidia-smi --query-gpu=utilization.gpu \
    --format=csv,noheader,nounits 2>/dev/null | sed -n '1{s/ //g;p}')
  [[ "$util" =~ ^[0-9]+$ ]] || return 0
  mkdir -p "$(dirname "$GPU0_IDLE_SAMPLES_FILE")"
  if (( util == 0 )); then
    count=$(cat "$GPU0_IDLE_SAMPLES_FILE" 2>/dev/null || printf 0)
    [[ "$count" =~ ^[0-9]+$ ]] || count=0
    count=$((count + 1))
  else
    count=0
  fi
  tmp="$GPU0_IDLE_SAMPLES_FILE.tmp.$$"
  printf '%s\n' "$count" >"$tmp"
  mv -f "$tmp" "$GPU0_IDLE_SAMPLES_FILE"
}

valid_l1_count() {
  "$PY_SYS" -S - "$TASKS" "$1" <<'PY' 2>/dev/null
import json, sys
from pathlib import Path
targets=set(json.loads(Path(sys.argv[1]).read_text())); latest={}
p=Path(sys.argv[2])
if p.is_file():
  for line in p.read_text(errors="replace").splitlines():
    try:r=json.loads(line)
    except (json.JSONDecodeError,TypeError):continue
    if r.get("task_id") in targets: latest[r["task_id"]]=r
def valid(r):
  if r.get("ca_analysis_failed") or str(r.get("final_failure_reason") or "").lower()=="infrastructure": return False
  if r.get("localization_result") and not r.get("localization_immutable_digest"): return False
  return not any(str(x.get("reflection_reason") or "").lower()=="infrastructure" for x in r.get("rounds") or [] if isinstance(x,dict))
print(sum(valid(r) for r in latest.values()))
PY
}

prediction_count() {
  "$PY_SYS" -S - "$1" <<'PY' 2>/dev/null
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
instance_ids = set()
if path.is_file():
  for line in path.read_text(errors="replace").splitlines():
    try:
      row = json.loads(line)
    except (json.JSONDecodeError, TypeError):
      continue
    instance_id = row.get("instance_id")
    if instance_id:
      instance_ids.add(str(instance_id))
print(len(instance_ids))
PY
}

gpu_snapshot() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';' || true
}

write_status() {
  local state=$1 phase=$2 note=$3 tmp="$STATUS.tmp.$$" at aj l2at l2j qphase q_at q_j q_at_export q_j_export
  at=$(valid_l1_count "$BASE/l1_agentracer/generation/results.jsonl" || printf 0)
  aj=$(valid_l1_count "$BASE/l1_llm_judge/generation/results.jsonl" || printf 0)
  l2at=$(generation_count "$BASE/new_l2_agentracer/generation/results.jsonl" || printf 0)
  l2j=$(generation_count "$BASE/new_l2_llm_judge/generation/results.jsonl" || printf 0)
  qphase=$(sed -n 's/^phase=//p' "$QROOT/supervisor.status" 2>/dev/null | tail -n1)
  q_at=$(sed -n 's/^agentracer_valid=//p' "$QROOT/supervisor.status" 2>/dev/null | tail -n1)
  q_j=$(sed -n 's/^llm_as_judge_valid=//p' "$QROOT/supervisor.status" 2>/dev/null | tail -n1)
  q_at_export=$(prediction_count "$QAT_PRED" || printf 0)
  q_j_export=$(prediction_count "$QJ_PRED" || printf 0)
  [[ "$q_at_export" == 90 ]] && q_at=90/90
  [[ "$q_j_export" == 90 ]] && q_j=90/90
  [[ -e "$QCMP/official_eval/evaluation/OFFICIAL_COMPLETE" ]] && qphase=complete
  {
    printf 'updated_at=%s\nstate=%s\nphase=%s\npid=%s\n' "$(date -Is)" "$state" "$phase" "$$"
    printf 'qwen_phase=%s\nqwen_agentracer=%s\nqwen_llm_as_judge=%s\n' "${qphase:-unknown}" "${q_at:-unknown}" "${q_j:-unknown}"
    printf 'gptoss_l1_agentracer=%s/106\ngptoss_l1_llm_judge=%s/106\n' "${at:-0}" "${aj:-0}"
    printf 'gptoss_l2_agentracer=%s/150\ngptoss_l2_llm_judge=%s/150\n' "${l2at:-0}" "${l2j:-0}"
    printf 'stall_watchdog=enabled,max_managed_test_seconds=%s,max_l2_log_idle_seconds=%s,gpu0_zero_samples=%s\n' \
      "$MAX_MANAGED_TEST_SECONDS" "$MAX_L2_LOG_IDLE_SECONDS" \
      "$(cat "$GPU0_IDLE_SAMPLES_FILE" 2>/dev/null || printf 0)"
    printf 'gpu_index_mem_mib_util_pct=%s\nnote=%s\n' "$(gpu_snapshot)" "$note"
  } >"$tmp"
  mv -f "$tmp" "$STATUS"
}

qwen_generation_handed_to_eval() {
  # The Lustre-backed generation counters can momentarily expose stale snapshots.
  # The exported prediction ledgers are the authoritative handoff artifacts: the
  # Qwen supervisor only starts official evaluation after both contain all 90
  # unique cases.  Requiring the eval phase prevents GPUs from being released
  # before the CPU evaluator has actually been launched.
  [[ "$(prediction_count "$QAT_PRED")" == 90 ]] \
    && [[ "$(prediction_count "$QJ_PRED")" == 90 ]] \
    && grep -Eq '^phase=(comparison_official_eval|complete)$' \
      "$QROOT/supervisor.status" 2>/dev/null \
    && { pid_alive "$QCMP/official_eval/evaluator.pid" \
      || [[ -e "$QCMP/official_eval/evaluation/OFFICIAL_TERMINAL" ]]; }
}

stop_pid_if_matches() {
  local file=$1 expected=$2 pid cmd
  pid=$(cat "$file" 2>/dev/null || true)
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  kill -0 "$pid" 2>/dev/null || return 0
  cmd=$(ps -p "$pid" -o args= 2>/dev/null || true)
  [[ "$cmd" == *"$expected"* ]] || return 0
  kill -TERM "$pid" 2>/dev/null || true
}

retire_qwen_stack() {
  local pid
  # Completion was checked above. Stop only exact managed Qwen processes.
  printf 'created_at=%s\nreason=Qwen comparison generation complete; official eval launched; GPUs handed to GPTOSS new MICA\n' \
    "$(date -Is)" >"$QROOT/GPU_HANDOFF_TO_GPTOSS.tmp.$$"
  mv -f "$QROOT/GPU_HANDOFF_TO_GPTOSS.tmp.$$" "$QROOT/GPU_HANDOFF_TO_GPTOSS"
  for pid in $(pgrep -f '^bash /root/MICA/code_ready/scripts/supervise_yingboyun_qwen35_9b_pipeline.sh$' 2>/dev/null || true); do
    kill -TERM "$pid" 2>/dev/null || true
  done
  stop_pid_if_matches "$QCMP/arms/agentracer_v2/formal-run.pid" run_ca_rewind_loop.py
  stop_pid_if_matches "$QCMP/arms/llm_as_judge/formal-run.pid" run_ca_rewind_loop.py
  local run_root="$QROOT/baseline/qwen35-9b-swe-lite-baseline-completion-20260912"
  stop_pid_if_matches "$run_root/services/gpu0/server.pid" Qwen3.5-9B
  stop_pid_if_matches "$run_root/services/gpu1/server.pid" Qwen3.5-9B
  stop_pid_if_matches "$run_root/services/vllm-sidecar-proxies/gpu0.pid" socat
  stop_pid_if_matches "$run_root/services/vllm-sidecar-proxies/gpu1.pid" socat
  printf '[%s] retired completed Qwen3.5-9B comparison stack\n' "$(date -Is)" >>"$LOG"
}

qwen_services_stopped() {
  local file pid
  for file in \
    "$QROOT/baseline/qwen35-9b-swe-lite-baseline-completion-20260912/services/gpu0/server.pid" \
    "$QROOT/baseline/qwen35-9b-swe-lite-baseline-completion-20260912/services/gpu1/server.pid"; do
    pid=$(cat "$file" 2>/dev/null || true)
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && return 1
  done
  return 0
}

start_services() {
  pid_alive "$STACK/supervisor.pid" && return 0
  mkdir -p "$STACK"
  cd "$CODE" || exit 1
  nohup setsid env ROOT="$STACK" SERVICES_ONLY=1 ACT_MAX_NUM_SEQS=2 \
    bash "$SERVICE_SCRIPT" >>"$STACK/launcher.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$STACK/launcher.pid"
}

services_ready() {
  grep -qx 'phase=services_ready' "$STACK/supervisor.status" 2>/dev/null \
    && curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null 2>&1 \
    && curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8011/health >/dev/null 2>&1 \
    && curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8012/health >/dev/null 2>&1
}

start_l1_eval() {
  local pred="$BASE/l1_official_eval/predictions" out="$BASE/l1_official_eval/evaluation" sock
  pid_alive "$BASE/l1_official_eval/evaluator.pid" && return 0
  mkdir -p "$pred/gptoss20b-new-l1-agentracer-test106" "$pred/gptoss20b-new-l1-llmjudge-test106" "$out"
  "$PY" "$EXPORTER" --results "$BASE/l1_agentracer/generation/results.jsonl" \
    --task-ids "$TASKS" --output "$pred/gptoss20b-new-l1-agentracer-test106/predictions.jsonl" \
    --manifest "$pred/gptoss20b-new-l1-agentracer-test106/provenance.jsonl" \
    --model-name gptoss20b-new-l1-agentracer-test106 >>"$LOG" 2>&1 || return 1
  "$PY" "$EXPORTER" --results "$BASE/l1_llm_judge/generation/results.jsonl" \
    --task-ids "$TASKS" --output "$pred/gptoss20b-new-l1-llmjudge-test106/predictions.jsonl" \
    --manifest "$pred/gptoss20b-new-l1-llmjudge-test106/provenance.jsonl" \
    --model-name gptoss20b-new-l1-llmjudge-test106 >>"$LOG" 2>&1 || return 1
  sock=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)
  [[ -n "$sock" ]] || return 1
  nohup setsid env MICA_SKIP_PER_CASE_BUILDER_PRUNE=1 "$PY" "$EVALUATOR" \
    --master-select "$TASKS" --predictions-root "$pred" \
    --model gptoss20b-new-l1-agentracer-test106 \
    --model gptoss20b-new-l1-llmjudge-test106 \
    --output-root "$out" --image-manifest "$IMAGE_MANIFEST" \
    --image-root "$IMAGE_ROOT" --dataset-json "$DATASET_JSON" \
    --python "$HARNESS_PY" --docker-host "unix://$sock" \
    --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" \
    --workers 1 --timeout 1800 --max-eval-attempts 3 --retry-seconds 30 \
    >>"$BASE/l1_official_eval/evaluator.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$BASE/l1_official_eval/evaluator.pid"
}

reopen_l1_eval_errors() {
  local out="$BASE/l1_official_eval/evaluation" round archive model status instance
  [[ -e "$out/OFFICIAL_TERMINAL" && ! -e "$out/OFFICIAL_COMPLETE" ]] || return 0
  pid_alive "$BASE/l1_official_eval/evaluator.pid" && return 0
  round=$(($(find "$out/retry_archive" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) + 1))
  archive="$out/retry_archive/round-$round"
  mkdir -p "$archive"
  for model in gptoss20b-new-l1-agentracer-test106 gptoss20b-new-l1-llmjudge-test106; do
    mkdir -p "$archive/$model/status" "$archive/$model/attempts"
    for status in "$out/models/$model/status"/*.json; do
      [[ -e "$status" ]] || continue
      if [[ $("$PY_SYS" -S -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$status") == eval_error ]]; then
        instance=$(basename "$status" .json)
        mv "$status" "$archive/$model/status/"
        [[ -e "$out/models/$model/attempts/$instance.count" ]] \
          && mv "$out/models/$model/attempts/$instance.count" "$archive/$model/attempts/"
      fi
    done
  done
  rm -f "$out/OFFICIAL_TERMINAL"
}

while ! qwen_generation_handed_to_eval; do
  write_status waiting waiting_for_qwen_comparisons \
    "Waiting for both Qwen3.5-9B 90-case generation ledgers to close and hand off to CPU official evaluation"
  sleep 10
done

retire_qwen_stack
for _ in $(seq 1 60); do
  qwen_services_stopped && break
  sleep 2
done

# CPU TestSpec evaluation must not wait behind GPU/model-service readiness.
# This ordering is especially important after a development-container restart,
# when DinD may already be healthy while /dev/nvidia* is still being remounted.
if [[ ! -e "$BASE/l1_official_eval/evaluation/OFFICIAL_COMPLETE" ]]; then
  reopen_l1_eval_errors
  start_l1_eval || true
fi

while ! services_ready; do
  start_services
  write_status running gptoss_service_startup \
    "Starting shared GPTOSS Act/locator/CA endpoint plus real attention/hidden-state MI hooks"
  sleep 10
done

while true; do
  terminate_overlong_managed_tests
  record_gpu0_idle_sample
  restart_stalled_online_workers
  at=$(valid_l1_count "$BASE/l1_agentracer/generation/results.jsonl" || printf 0)
  aj=$(valid_l1_count "$BASE/l1_llm_judge/generation/results.jsonl" || printf 0)
  if (( at < 106 || aj < 106 )); then
    bash "$L1_LAUNCHER" all >>"$LOG" 2>&1 || true
    write_status running new_l1_generation \
      "L1-AgentTracer and L1-LLMJudge run concurrently on the frozen 106-case baseline-unresolved test set; MI and frozen skills enrich redo only"
    sleep 60
    continue
  fi
  if [[ -e "$BASE/l1_official_eval/evaluation/OFFICIAL_TERMINAL" \
        && ! -e "$BASE/l1_official_eval/evaluation/OFFICIAL_COMPLETE" ]]; then
    reopen_l1_eval_errors
    start_l1_eval || true
    write_status running new_l1_official_eval_repair \
      "Retrying only official-eval infrastructure errors; method outputs remain frozen"
    sleep 60
    continue
  fi
  if [[ -x "$ONLINE_LAUNCHER" ]]; then
    # CPU TestSpec evaluation and GPU online generation are independent.  The
    # launcher itself fails closed until the frozen train/dev calibration and
    # full transaction preflight are present.
    bash "$ONLINE_LAUNCHER" all >>"$LOG" 2>&1 || true
  fi
  if [[ ! -e "$BASE/l1_official_eval/evaluation/OFFICIAL_COMPLETE" ]]; then
    start_l1_eval || true
    write_status running new_l1_official_eval_and_new_l2_generation \
      "CPU official TestSpec evaluation continues while both prospective test150 transactional new-L2 arms run on the shared GPU services"
    sleep 60
    continue
  fi
  if [[ ! -x "$ONLINE_LAUNCHER" ]]; then
    write_status waiting new_l2_l3_protocol_gate \
      "New L1 is terminal; refusing to run old_L2/old_L3 under new names. Waiting for the audited prospective-all-test transactional online launcher"
    sleep 300
    continue
  fi
  bash "$ONLINE_LAUNCHER" all >>"$LOG" 2>&1 || true
  write_status running new_l2_generation \
    "Prospective test150 new L2 arms admitted after train/dev calibration, immutable localization, full transaction, and external-validation gates"
  sleep 60
done
