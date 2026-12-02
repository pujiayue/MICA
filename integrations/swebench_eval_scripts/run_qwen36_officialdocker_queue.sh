#!/usr/bin/env bash
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE="${QUEUE:-$ROOT/openhands_swebench_lite/runs/queues/swebench_lite_300_queue.jsonl}"
# The single-instance runner is shared by Lite and Verified.  Infer the
# benchmark from the queue unless the caller explicitly provides it; without
# this, Verified silently falls back to the Lite task/image manifests.
if [[ -z "${OPENHANDS_SWEBENCH_BENCHMARK:-}" ]]; then
  case "$QUEUE" in
    *verified*) OPENHANDS_SWEBENCH_BENCHMARK="verified" ;;
    *) OPENHANDS_SWEBENCH_BENCHMARK="lite" ;;
  esac
fi
export OPENHANDS_SWEBENCH_BENCHMARK
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
MAX_ITERATIONS="${MAX_ITERATIONS:-500}"
MAX_ITERATIONS_STEP="${MAX_ITERATIONS_STEP:-200}"
OUTPUT="${OUTPUT:-$ROOT/openhands_swebench_lite/runs/predictions/qwen36_openhands_officialdocker_${RUN_ID}.jsonl}"
LOG_DIR="${LOG_DIR:-$ROOT/openhands_swebench_lite/runs/queue_logs/qwen36_officialdocker_${RUN_ID}}"
PYTHON="${PYTHON:-$ROOT/agent_safety/OpenHands/.venv/bin/python}"
RUN_ONE="$ROOT/openhands_swebench_lite/scripts/run_generation_instance.py"
REQUEUE_FAILED="${REQUEUE_FAILED:-0}"
MAX_RETRIES="${MAX_RETRIES:-0}" # 0 means retry indefinitely; no case is dropped.
RETRY_MISSING_IMAGES="${RETRY_MISSING_IMAGES:-1}"
POST_CASE_HOOK="${POST_CASE_HOOK:-}"

mkdir -p "$LOG_DIR" "$(dirname "$OUTPUT")"
MAX_ITERATIONS_DIR="$LOG_DIR/max_iterations"
mkdir -p "$MAX_ITERATIONS_DIR"

export DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016"
export RUNTIME_STARTUP_TIMEOUT="${RUNTIME_STARTUP_TIMEOUT:-120}"
export OPENHANDS_DISABLE_AGENT_SKILLS="${OPENHANDS_DISABLE_AGENT_SKILLS:-0}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1

echo "run_id=$RUN_ID"
echo "queue=$QUEUE"
echo "benchmark=$OPENHANDS_SWEBENCH_BENCHMARK"
echo "output=$OUTPUT"
echo "log_dir=$LOG_DIR"
echo "max_iterations=$MAX_ITERATIONS"
echo "max_iterations_step=$MAX_ITERATIONS_STEP"
echo "runtime_startup_timeout=$RUNTIME_STARTUP_TIMEOUT"
echo "disable_agent_skills=$OPENHANDS_DISABLE_AGENT_SKILLS"
echo "requeue_failed=$REQUEUE_FAILED max_retries=$MAX_RETRIES retry_missing_images=$RETRY_MISSING_IMAGES post_case_hook=$POST_CASE_HOOK"
echo "started_at=$(date -Is)"

"$PYTHON" - "$OUTPUT" "$LOG_DIR/completed_predictions.txt" <<'PY'
import json
import sys
from pathlib import Path

predictions = Path(sys.argv[1])
out = Path(sys.argv[2])
completed = set()
if predictions.exists():
    for line in predictions.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("generation_status") == "completed" and str(row.get("model_patch", "")).strip():
            # Older predictions did not carry error_markers. Re-open their
            # log before deciding that an empty-patch row is evaluable.
            markers = row.get("generation_error_markers") or []
            log_path = Path(str(row.get("openhands_log", "")))
            if not str(row.get("model_patch", "")).strip() and not markers and log_path.exists():
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                markers = [m for m in (
                    "STATUS$ERROR", "ERROR_LLM_INTERNAL_SERVER_ERROR", "RemoteProtocolError",
                    "InternalServerError", "Traceback (most recent call)", "CUDA out of memory",
                    "Connection refused", "ReadTimeout", "RetryError", "Exception while running agent",
                    "Failed to start runtime", "exit code 252", "Agent reached maximum iteration",
                    "MaxIterationsReached", "maximum iterations", "max iterations reached",
                    "reached the iteration limit",
                ) if m in log_text]
            if not markers and str(row.get("model_patch", "")).strip():
                completed.add(str(row.get("instance_id", "")))
out.write_text("\n".join(sorted(completed)) + ("\n" if completed else ""), encoding="utf-8")
print(f"completed_predictions={len(completed)}")
PY

"$PYTHON" - "$QUEUE" "$LOG_DIR/missing_images.txt" <<'PY'
import json
import sys
from pathlib import Path

queue = Path(sys.argv[1])
missing_path = Path(sys.argv[2])
missing = []
for line in queue.read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if not row.get("eval_image_available", row.get("image_available", False)):
        missing.append(row["instance_id"])
missing_path.write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
print(f"missing_images={len(missing)}")
PY

"$PYTHON" - "$QUEUE" "$LOG_DIR/task_ids.txt" <<'PY'
import json
import sys
from pathlib import Path

queue = Path(sys.argv[1])
out = Path(sys.argv[2])
ids = []
for line in queue.read_text().splitlines():
    if line.strip():
        ids.append(json.loads(line)["instance_id"])
out.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
print(f"task_ids={len(ids)}")
PY

completed=0
failed=0
skipped=0

declare -A retry_counts=()
declare -a pending_ids=()

case_max_iterations() {
  local instance_id="$1"
  local state="$MAX_ITERATIONS_DIR/${instance_id//[^A-Za-z0-9_.-]/_}.txt"
  if [[ -s "$state" ]] && [[ "$(<"$state")" =~ ^[0-9]+$ ]]; then
    cat "$state"
  else
    echo "$MAX_ITERATIONS"
  fi
}

case_hit_max_iterations() {
  local instance_id="$1"
  "$PYTHON" - "$OUTPUT" "$instance_id" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
instance_id = sys.argv[2]
latest = None
for line in output.read_text(encoding="utf-8", errors="replace").splitlines():
    if not line.strip():
        continue
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if row.get("instance_id") == instance_id:
        latest = row
if latest and latest.get("max_iterations_reached"):
    print("1")
else:
    print("0")
PY
}
while IFS= read -r instance_id; do
  if [[ -z "$instance_id" ]]; then
    continue
  fi
  pending_ids+=("$instance_id")
done < "$LOG_DIR/task_ids.txt"

pass=0
while ((${#pending_ids[@]} > 0)); do
  pass=$((pass + 1))
  current_ids=("${pending_ids[@]}")
  pending_ids=()
  for instance_id in "${current_ids[@]}"; do
  if [[ "$RETRY_MISSING_IMAGES" != "1" ]] && grep -qx "$instance_id" "$LOG_DIR/missing_images.txt"; then
    echo "[$(date -Is)] SKIP missing-image $instance_id" | tee -a "$LOG_DIR/progress.log"
    skipped=$((skipped + 1))
    continue
  fi
  if grep -qx "$instance_id" "$LOG_DIR/completed_predictions.txt"; then
    echo "[$(date -Is)] SKIP completed-prediction $instance_id" | tee -a "$LOG_DIR/progress.log"
    skipped=$((skipped + 1))
    continue
  fi

  echo "[$(date -Is)] START $instance_id" | tee -a "$LOG_DIR/progress.log"
  case_iterations="$(case_max_iterations "$instance_id")"
  if "$PYTHON" "$RUN_ONE" "$instance_id" \
      --output "$OUTPUT" \
      --max-iterations "$case_iterations" \
      > "$LOG_DIR/${instance_id}.stdout.log" 2>&1; then
    completed=$((completed + 1))
    echo "[$(date -Is)] DONE $instance_id completed=$completed failed=$failed skipped=$skipped" | tee -a "$LOG_DIR/progress.log"
    if [[ -n "$POST_CASE_HOOK" ]]; then
      "$POST_CASE_HOOK" "$instance_id" "$OUTPUT" >> "$LOG_DIR/${instance_id}.eval.log" 2>&1 || \
        echo "[$(date -Is)] POST_HOOK_FAIL $instance_id" | tee -a "$LOG_DIR/progress.log"
    fi
  else
    rc=$?
    failed=$((failed + 1))
    echo "[$(date -Is)] FAIL rc=$rc $instance_id completed=$completed failed=$failed skipped=$skipped" | tee -a "$LOG_DIR/progress.log"
    if [[ "$REQUEUE_FAILED" == "1" ]]; then
      if [[ "$(case_hit_max_iterations "$instance_id")" == "1" ]]; then
        next_iterations=$((case_iterations + MAX_ITERATIONS_STEP))
        printf '%s\n' "$next_iterations" > "$MAX_ITERATIONS_DIR/${instance_id//[^A-Za-z0-9_.-]/_}.txt"
        echo "[$(date -Is)] MAX_ITERATIONS_REQUEUE instance=$instance_id previous=$case_iterations next=$next_iterations" | tee -a "$LOG_DIR/progress.log"
      fi
      retry_counts["$instance_id"]=$(( ${retry_counts["$instance_id"]:-0} + 1 ))
      if (( MAX_RETRIES <= 0 || retry_counts["$instance_id"] <= MAX_RETRIES )); then
        pending_ids+=("$instance_id")
        echo "[$(date -Is)] REQUEUE pass=$pass retry=${retry_counts[$instance_id]} $instance_id" | tee -a "$LOG_DIR/progress.log"
      else
        echo "[$(date -Is)] DROP_AFTER_RETRIES retry=${retry_counts[$instance_id]} $instance_id" | tee -a "$LOG_DIR/progress.log"
      fi
    fi
  fi
  done
done

echo "finished_at=$(date -Is)"
echo "completed=$completed failed=$failed skipped=$skipped output=$OUTPUT"
