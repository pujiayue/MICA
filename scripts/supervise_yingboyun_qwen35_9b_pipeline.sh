#!/usr/bin/env bash
set -uo pipefail

CODE=/root/MICA/code_ready
ROOT=/root/data/mica_experiments/qwen35_9b_swe_lite_full300
MODEL=/root/data/models/Qwen3.5-9B
RUN_ID=qwen35-9b-swe-lite-baseline-completion-20260912
RUN_ROOT="$ROOT/current/baseline/$RUN_ID"
SELECT="$ROOT/preparation/select/baseline_rerun7.txt"
RERUN_MODEL=qwen35-9b-act-baseline-rerun7
RERUN_PRED="$ROOT/current/official_eval/predictions"
RERUN_EVAL="$ROOT/current/official_eval/evaluation"
FINAL_BASE="$ROOT/current/final_baseline"
COMPARE=/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b
IMPORTED_METHODS="$ROOT/imported_from_gaoling138_20260911/artifacts/mica_methods_test150_20260909/qwen35_9b"
COMPARE_PRED="$COMPARE/official_eval/predictions"
COMPARE_EVAL="$COMPARE/official_eval/evaluation"
PREP="$CODE/scripts/prepare_qwen35_9b_continuation.py"
LAUNCH_BASE="$CODE/scripts/launch_qwen35_9b_durable_baseline_completion.sh"
LAUNCH_COMPARE="$CODE/scripts/run_yingboyun_qwen35_9b_comparison_arms.sh"
EVALUATOR="$CODE/scripts/run_yingboyun_comparison_official_eval.py"
BUILDKIT_WORKER="$CODE/scripts/run_yingboyun_lite_buildkit_case.py"
IMAGE_MANIFEST="$CODE/data/swebench_lite_image_manifest.tsv"
IMAGE_ROOT=/root/data/swebench_lite_official_images
DATASET_JSON="$CODE/integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
HARNESS_PY="$CODE/integrations/openhands-benchmarks/.venv/bin/python"
VLLM_PY=/root/data/mica_runtime/venvs/vllm-server/bin/python
STATUS="$ROOT/current/supervisor.status"
LOG="$ROOT/current/supervisor.log"
PID_FILE="$ROOT/current/supervisor.pid"
LOCK=/root/.cache/mica/qwen35_9b_supervisor.lock
GPU_HANDOFF="$ROOT/current/GPU_HANDOFF_TO_GPTOSS"

# The successor supervisor creates this marker only after both comparison
# generation ledgers are complete and official evaluation has been launched.
# Cron may continue invoking this script, but it must never reclaim the GPUs.
[[ -e "$GPU_HANDOFF" ]] && exit 0

mkdir -p "$ROOT/current" "$RERUN_EVAL" "$COMPARE_EVAL" "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -n 9 || exit 0
printf '%s\n' "$$" >"$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT
trap 'exit 0' TERM INT

count_files() {
  find "$1" -mindepth 1 -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '
}

pid_alive() {
  local file=$1 pid
  [[ -s "$file" ]] || return 1
  pid=$(<"$file")
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

model_ready() {
  "$VLLM_PY" - "$MODEL" <<'PY' >/dev/null 2>&1
import json, sys
from pathlib import Path
from safetensors import safe_open
root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
assert len(shards) == 4 and index["metadata"]["total_size"] == 19306216416
assert not list(root.rglob("*.incomplete"))
for name in shards:
    path = root / name
    assert path.is_file() and path.stat().st_size > 0
    with safe_open(path, framework="pt") as source:
        next(iter(source.keys()), None)
PY
}

serving_healthy() {
  local port
  for port in 8010 8011; do
    curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
      "http://127.0.0.1:$port/health" >/dev/null 2>&1 || return 1
    curl -fsS --max-time 5 -H 'Authorization: Bearer token-mica' \
      "http://127.0.0.1:$port/v1/models" 2>/dev/null | \
      grep -Fq 'Qwen3.5-9B' || return 1
  done
}

ensure_download() {
  pgrep -f '^/root/data/mica_runtime/venvs/vllm-server/bin/python -c from huggingface_hub import snapshot_download' >/dev/null && return 0
  nohup env HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=1800 \
    "$VLLM_PY" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-9B", local_dir="/root/data/models/Qwen3.5-9B", max_workers=2))' \
    >>"$ROOT/runtime/model_download.log" 2>&1 </dev/null &
  printf '%s\n' "$!" >"$ROOT/runtime/model_download.pid"
}

valid_method_count() {
  python3 -S - "$COMPARE/frozen/test_unresolved.json" "$@" <<'PY' 2>/dev/null
import json, sys, time
from pathlib import Path

def read_lines(path: Path) -> list[str]:
    # The persistent Lustre mount can briefly return ENOENT while another
    # process atomically publishes results.jsonl. Retry the open itself, not
    # only exists(), because lookup can race between those two operations.
    for _ in range(50):
        try:
            return path.read_text(errors="replace").splitlines()
        except (FileNotFoundError, OSError):
            time.sleep(0.2)
    return []

targets = set(json.loads(Path(sys.argv[1]).read_text()))
latest = {}
for name in sys.argv[2:]:
    for line in read_lines(Path(name)):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id in targets:
            latest[task_id] = row

def valid(row):
    if row.get("ca_analysis_failed") or str(row.get("final_failure_reason") or "").lower() == "infrastructure":
        return False
    return not any(
        str(item.get("reflection_reason") or "").lower() == "infrastructure"
        for item in row.get("rounds") or [] if isinstance(item, dict)
    )

print(sum(valid(row) for row in latest.values()))
PY
}

refresh_progress_snapshot() {
  local source=$1 target=$2 temporary="${2}.tmp.$$"
  mkdir -p "$(dirname "$target")"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if cp -f -- "$source" "$temporary" 2>/dev/null; then
      if [[ -s "$target" ]] && (( $(wc -l <"$temporary") < $(wc -l <"$target") )); then
        rm -f -- "$temporary"
        return 1
      fi
      mv -f -- "$temporary" "$target"
      return 0
    fi
    rm -f -- "$temporary"
    sleep 0.2
  done
  return 1
}

write_status() {
  local phase=$1 note=${2:-} tmp="$STATUS.tmp.$$"
  local done failed gpu method_a method_j previous_a previous_j snapshot_a snapshot_j
  done=$(count_files "$RUN_ROOT/state/done")
  failed=$(count_files "$RUN_ROOT/state/failed")
  gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';' || true)
  # Keep monitoring snapshots on the local system disk. The authoritative
  # ledgers remain on persistent storage, but Lustre can transiently hide a
  # freshly replaced directory entry and make status counts regress.
  snapshot_a="/root/.cache/mica/qwen35_9b_progress_snapshots/agentracer_v2.results.jsonl"
  snapshot_j="/root/.cache/mica/qwen35_9b_progress_snapshots/llm_as_judge.results.jsonl"
  refresh_progress_snapshot "$COMPARE/arms/agentracer_v2/generation/results.jsonl" "$snapshot_a" || true
  refresh_progress_snapshot "$COMPARE/arms/llm_as_judge/generation/results.jsonl" "$snapshot_j" || true
  method_a=$(valid_method_count \
    "$IMPORTED_METHODS/agentracer/swe_lite/recovery/generation/results.jsonl" \
    "$snapshot_a" \
    "$COMPARE/arms/agentracer_v2/generation/results.jsonl" || true)
  method_j=$(valid_method_count \
    "$IMPORTED_METHODS/llm_judge/swe_lite/recovery/generation/results.jsonl" \
    "$snapshot_j" \
    "$COMPARE/arms/llm_as_judge/generation/results.jsonl" || true)
  previous_a=$(sed -n 's/^agentracer_valid=\([0-9][0-9]*\)\/90$/\1/p' "$STATUS" 2>/dev/null || true)
  previous_j=$(sed -n 's/^llm_as_judge_valid=\([0-9][0-9]*\)\/90$/\1/p' "$STATUS" 2>/dev/null || true)
  [[ "$method_a" =~ ^[0-9]+$ ]] || method_a=0
  [[ "$method_j" =~ ^[0-9]+$ ]] || method_j=0
  if [[ "$previous_a" =~ ^[0-9]+$ ]] && (( method_a < previous_a )); then method_a=$previous_a; fi
  if [[ "$previous_j" =~ ^[0-9]+$ ]] && (( method_j < previous_j )); then method_j=$previous_j; fi
  {
    printf 'updated_at=%s\nstate=running\nphase=%s\npid=%s\n' "$(date -Is)" "$phase" "$$"
    printf 'model_bytes=%s\nbaseline_generation=%s/7\nbaseline_generation_failed=%s\n' "$(du -sb "$MODEL" 2>/dev/null | awk '{print $1}')" "$done" "$failed"
    printf 'baseline_official_complete=%s\nagentracer_valid=%s/90\nllm_as_judge_valid=%s/90\n' "$([[ -e "$FINAL_BASE/BASELINE_OFFICIAL_COMPLETE" ]] && echo yes || echo no)" "${method_a:-0}" "${method_j:-0}"
    printf 'gpu_index_mem_mib_util_pct=%s\nnote=%s\n' "$gpu" "$note"
  } >"$tmp"
  mv -f "$tmp" "$STATUS"
}

start_baseline_launcher() {
  local force=${1:-0}
  if (( force == 0 )) && workers_alive; then return; fi
  if pid_alive "$ROOT/current/baseline-launcher.pid"; then return; fi
  nohup setsid bash "$LAUNCH_BASE" >>"$ROOT/current/baseline-launcher.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$ROOT/current/baseline-launcher.pid"
}

workers_alive() {
  pid_alive "$RUN_ROOT/workers/gpu0/worker.pid" || pid_alive "$RUN_ROOT/workers/gpu1/worker.pid"
}

reopen_generation_failures() {
  local failed round archive
  failed=$(count_files "$RUN_ROOT/state/failed")
  (( failed > 0 )) || return 0
  workers_alive && return 0
  round=$(($(find "$RUN_ROOT/state/retry_archive" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) + 1))
  archive="$RUN_ROOT/state/retry_archive/round-$round"
  mkdir -p "$archive/failed" "$archive/failure_counts"
  for path in "$RUN_ROOT/state/failed"/*; do [[ -e "$path" ]] && mv "$path" "$archive/failed/"; done
  for path in "$RUN_ROOT/state/failure_counts"/*; do [[ -e "$path" ]] && mv "$path" "$archive/failure_counts/"; done
  printf 'reopened_at=%s\nreason=generation_errors_remain_retryable_until_binary_baseline_closure\n' "$(date -Is)" >"$archive/audit.status"
}

start_rerun_eval() {
  local socket
  pid_alive "$ROOT/current/official-eval.pid" && return
  socket=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)
  [[ -n "$socket" ]] || return
  nohup setsid env MICA_SKIP_PER_CASE_BUILDER_PRUNE=1 python3 -S "$EVALUATOR" \
    --master-select "$SELECT" --predictions-root "$RERUN_PRED" \
    --model "$RERUN_MODEL" --output-root "$RERUN_EVAL" \
    --image-manifest "$IMAGE_MANIFEST" --image-root "$IMAGE_ROOT" \
    --dataset-json "$DATASET_JSON" --python "$HARNESS_PY" \
    --docker-host "unix://$socket" --transport buildkit \
    --buildkit-worker "$BUILDKIT_WORKER" --workers 1 --timeout 1800 \
    --max-eval-attempts 3 --retry-seconds 30 \
    >>"$ROOT/current/official-eval.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$ROOT/current/official-eval.pid"
}

retry_nonbinary_eval() {
  [[ -e "$RERUN_EVAL/OFFICIAL_TERMINAL" && ! -e "$RERUN_EVAL/OFFICIAL_COMPLETE" ]] || return 0
  pid_alive "$ROOT/current/official-eval.pid" && return 0
  local round archive status instance
  round=$(($(find "$RERUN_EVAL/retry_archive" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) + 1))
  archive="$RERUN_EVAL/retry_archive/round-$round"
  mkdir -p "$archive/status" "$archive/attempts"
  for status in "$RERUN_EVAL/models/$RERUN_MODEL/status"/*.json; do
    [[ -e "$status" ]] || continue
    if [[ $(python3 -S -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$status") == eval_error ]]; then
      instance=$(basename "$status" .json)
      mv "$status" "$archive/status/"
      [[ -e "$RERUN_EVAL/models/$RERUN_MODEL/attempts/$instance.count" ]] && mv "$RERUN_EVAL/models/$RERUN_MODEL/attempts/$instance.count" "$archive/attempts/"
    fi
  done
  rm -f "$RERUN_EVAL/OFFICIAL_TERMINAL"
}

start_method_eval() {
  local socket
  pid_alive "$COMPARE/official_eval/evaluator.pid" && return
  socket=$(find /var/ebcloud -path '*/dind/docker.sock' -type s -print -quit 2>/dev/null || true)
  [[ -n "$socket" ]] || return
  nohup setsid env MICA_SKIP_PER_CASE_BUILDER_PRUNE=1 python3 -S "$EVALUATOR" \
    --master-select "$COMPARE/frozen/test_unresolved.json" \
    --predictions-root "$COMPARE_PRED" \
    --model qwen35-9b-agenttracer-v2-test90 \
    --model qwen35-9b-llm-as-judge-test90 \
    --output-root "$COMPARE_EVAL" --image-manifest "$IMAGE_MANIFEST" \
    --image-root "$IMAGE_ROOT" --dataset-json "$DATASET_JSON" \
    --python "$HARNESS_PY" --docker-host "unix://$socket" \
    --transport buildkit --buildkit-worker "$BUILDKIT_WORKER" \
    --workers 1 --timeout 1800 --max-eval-attempts 3 --retry-seconds 30 \
    >>"$COMPARE/official_eval/evaluator.log" 2>&1 </dev/null 9>&- &
  printf '%s\n' "$!" >"$COMPARE/official_eval/evaluator.pid"
}

python3 -S "$PREP" init-comparison >>"$LOG" 2>&1

while true; do
  if ! model_ready; then
    ensure_download
    write_status model_download "Downloading verified 4-shard Qwen3.5-9B to persistent storage"
    sleep 60
    continue
  fi

  if ! serving_healthy; then
    start_baseline_launcher 1
    write_status model_service_recovery \
      "A Qwen3.5-9B endpoint is unhealthy; the managed launcher is repairing both service slots"
    sleep 60
    continue
  fi

  done_count=$(count_files "$RUN_ROOT/state/done")
  failed_count=$(count_files "$RUN_ROOT/state/failed")
  if (( done_count < 7 )); then
    if (( done_count + failed_count >= 7 )); then reopen_generation_failures; fi
    start_baseline_launcher
    # GPU0 is reserved for AgentTracer while GPU1 closes the remaining
    # baseline generation cases.  Reassert the arm every supervisor cycle so
    # an infrastructure exit is repaired before baseline completion.  The
    # comparison launcher is idempotent and filters strictly through the
    # frozen test150 official-unresolved list.
    bash "$LAUNCH_COMPARE" agenttracer_v2 >>"$LOG" 2>&1 || true
    write_status baseline_generation "GPU0 AgentTracer on frozen test150 official-unresolved; GPU1 baseline completion; one serialized BuildKit lane; max_iterations=500"
    sleep 60
    continue
  fi

  if [[ ! -e "$RERUN_EVAL/OFFICIAL_COMPLETE" ]]; then
    if [[ ! -s "$RERUN_PRED/$RERUN_MODEL/predictions.jsonl" ]]; then
      python3 -S "$PREP" export-rerun >>"$LOG" 2>&1 || { sleep 30; continue; }
    fi
    retry_nonbinary_eval
    start_rerun_eval
    write_status baseline_official_eval "BuildKit official TestSpec evaluation for the 7 completion cases"
    sleep 60
    continue
  fi

  if [[ ! -e "$FINAL_BASE/BASELINE_OFFICIAL_COMPLETE" ]]; then
    python3 -S "$PREP" consolidate-baseline >>"$LOG" 2>&1 || { sleep 30; continue; }
  fi

  if ! python3 -S "$PREP" export-methods >>"$LOG" 2>&1; then
    bash "$LAUNCH_COMPARE" all >>"$LOG" 2>&1 || true
    write_status comparison_generation "Baseline is frozen 300/300 binary; AgentTracer and LLM-as-Judge resume on 90 test-unresolved cases"
    sleep 60
    continue
  fi

  if [[ ! -e "$COMPARE_EVAL/OFFICIAL_TERMINAL" ]]; then
    start_method_eval
    write_status comparison_official_eval "Both 90-case comparison ledgers complete; official evaluation running"
    sleep 60
    continue
  fi

  write_status complete "Baseline and both requested comparison methods are terminal"
  sleep 300
done
