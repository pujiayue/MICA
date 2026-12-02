#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; echo "[error] line=$LINENO rc=$rc at=$(date -Is)" | tee -a "${LOG_DIR:-/tmp/qwen36_verified_pipeline_error.log}" >&2; exit $rc' ERR

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENHANDS_SWEBENCH_BENCHMARK=verified

RUN_ID="${RUN_ID:-qwen36_verified_baseline_$(date +%Y%m%d_%H%M%S)}"
QUEUE="${QUEUE:-$ROOT/openhands_swebench_verified/runs/queues/swebench_verified_500_queue.jsonl}"
MAX_ITERATIONS="${MAX_ITERATIONS:-500}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"
BUILD_TIMEOUT="${BUILD_TIMEOUT:-3600}"
PREBUILD_RETRIES="${PREBUILD_RETRIES:-2}"

PREDICTIONS="${PREDICTIONS:-$ROOT/openhands_swebench_verified/runs/predictions/qwen36_openhands_verified_${RUN_ID}.jsonl}"
LOG_DIR="${LOG_DIR:-$ROOT/openhands_swebench_verified/runs/pipeline_logs/$RUN_ID}"
RESULT_DIR="${RESULT_DIR:-$ROOT/openhands_swebench_verified/runs/baseline_results/$RUN_ID}"
export OPENHANDS_SWEBENCH_REPORT_DIR="${OPENHANDS_SWEBENCH_REPORT_DIR:-$ROOT/openhands_swebench_verified/runs/reports}"

mkdir -p "$LOG_DIR" "$RESULT_DIR" "$(dirname "$PREDICTIONS")" "$OPENHANDS_SWEBENCH_REPORT_DIR"

if [[ -z "${DOCKER_HOST:-}" || "${DOCKER_HOST}" != unix://* || ! -S "${DOCKER_HOST#unix://}" ]]; then
  export DOCKER_HOST="unix:///tmp/xdg-run-1016/docker.sock"
  export XDG_RUNTIME_DIR="/tmp/xdg-run-1016"
else
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$(dirname "${DOCKER_HOST#unix://}")}"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY=localhost,127.0.0.1

{
  echo "run_id=$RUN_ID"
  echo "model=Qwen3.6-35B-A3B"
  echo "base_url=http://127.0.0.1:8010/v1"
  echo "queue=$QUEUE"
  echo "predictions=$PREDICTIONS"
  echo "log_dir=$LOG_DIR"
  echo "result_dir=$RESULT_DIR"
  echo "report_dir=$OPENHANDS_SWEBENCH_REPORT_DIR"
  echo "started_at=$(date -Is)"
} | tee "$LOG_DIR/pipeline.log"

echo "[stage] prebuild_runtime_images $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
"$ROOT/agent_safety/OpenHands/.venv/bin/python" \
  "$ROOT/openhands_swebench_lite/scripts/prebuild_openhands_runtime_images.py" \
  --queue "$QUEUE" \
  --retries "$PREBUILD_RETRIES" \
  --build-timeout "$BUILD_TIMEOUT" \
  > "$LOG_DIR/prebuild.log" 2>&1

echo "[stage] qwen36_generation $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
RUN_ID="$RUN_ID" \
QUEUE="$QUEUE" \
OUTPUT="$PREDICTIONS" \
LOG_DIR="$LOG_DIR/queue" \
MAX_ITERATIONS="$MAX_ITERATIONS" \
PYTHON="$ROOT/agent_safety/OpenHands/.venv/bin/python" \
"$ROOT/openhands_swebench_lite/scripts/run_qwen36_officialdocker_queue.sh" \
  > "$LOG_DIR/generation.log" 2>&1

echo "[stage] swebench_evaluation $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
"$ROOT/openhands_swebench_lite/scripts/evaluate_predictions.sh" \
  "$PREDICTIONS" \
  "$RUN_ID" \
  "$EVAL_WORKERS" \
  > "$LOG_DIR/evaluation.log" 2>&1

echo "[stage] export_success_failure $(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
"$ROOT/agent_safety/OpenHands/.venv/bin/python" - "$RUN_ID" "$PREDICTIONS" "$RESULT_DIR" "$OPENHANDS_SWEBENCH_REPORT_DIR" <<'PY'
import json
import sys
from pathlib import Path

run_id = sys.argv[1]
predictions = Path(sys.argv[2])
result_dir = Path(sys.argv[3])
reports = Path(sys.argv[4])

submitted = []
if predictions.exists():
    for line in predictions.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            submitted.append(json.loads(line)["instance_id"])

report_candidates = []
if reports.exists():
    report_candidates = sorted(
        [p for p in reports.rglob("*.json") if run_id in str(p)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

report_path = None
report = None
for path in report_candidates:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        continue
    if isinstance(data, dict) and ("resolved" in data or "unresolved" in data):
        report_path = path
        report = data
        break

result_dir.mkdir(parents=True, exist_ok=True)
if report is None:
    summary = {
        "run_id": run_id,
        "predictions": str(predictions),
        "submitted_count": len(set(submitted)),
        "report_found": False,
        "searched_reports": [str(p) for p in report_candidates[:20]],
    }
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raise SystemExit("Could not find SWE-bench report JSON with resolved/unresolved keys")

resolved = sorted(set(report.get("resolved", [])))
unresolved = sorted(set(report.get("unresolved", [])))
if not unresolved and submitted:
    unresolved = sorted(set(submitted) - set(resolved))

(result_dir / "resolved_cases.txt").write_text("\n".join(resolved) + ("\n" if resolved else ""), encoding="utf-8")
(result_dir / "unresolved_cases.txt").write_text("\n".join(unresolved) + ("\n" if unresolved else ""), encoding="utf-8")
summary = {
    "run_id": run_id,
    "predictions": str(predictions),
    "report": str(report_path),
    "submitted_count": len(set(submitted)),
    "resolved_count": len(resolved),
    "unresolved_count": len(unresolved),
    "resolved_cases_file": str(result_dir / "resolved_cases.txt"),
    "unresolved_cases_file": str(result_dir / "unresolved_cases.txt"),
}
(result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

echo "finished_at=$(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
