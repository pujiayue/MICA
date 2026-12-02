#!/usr/bin/env bash
# Regenerate and officially evaluate Qwen3.6 baseline cases whose SDK history
# was cross-contaminated by a different repository conversation.
set -euo pipefail

ROOT="/new_disk1/jiayue_pu_data/code_ready"
BENCH="$ROOT/official_benchmarks/sources/openhands-benchmarks"
PROJECT="$ROOT/mica_project"
QUEUE="/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801"
OUT="/new_disk1/jiayue_pu_data/qwen36_history_repair_20260803"
LOG="$OUT/repair.log"

mkdir -p "$OUT"
export DOCKER_HOST="unix:///tmp/xdg-run-1016-datasets/docker.sock"
export XDG_RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
export NO_PROXY="localhost,127.0.0.1,183.174.228.138,183.174.228.159"
export OPENHANDS_SUPPRESS_BANNER=1
export CONVERSATION_TIMEOUT=10800
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

until curl --noproxy '*' -fsS --max-time 10 \
  -H 'Authorization: Bearer token-mica' \
  http://127.0.0.1:8010/v1/models | grep -q 'Qwen3.6-35B-A3B'; do
  printf '[%s] waiting for Qwen3.6 endpoint\n' "$(date -Is)" >>"$LOG"
  sleep 30
done

run_dataset() {
  local short="$1" dataset="$2" select="$3"
  local gen="$OUT/outputs/$short" eval_root="$OUT/eval/${short}_official"
  mkdir -p "$gen" "$eval_root"
  printf '[%s] %s generation start; cases=%s max_iterations=500\n' \
    "$(date -Is)" "$short" "$(wc -l <"$select")" | tee -a "$LOG"
  (
    cd "$BENCH"
    "$BENCH/.venv/bin/python" -m benchmarks.swebench.run_infer \
      .llm_config/qwen36_local_mica_docker.json \
      --workspace docker --num-workers 1 --n-critic-runs 1 --max-retries 0 \
      --select "$select" --output-dir "$gen" \
      --note "qwen36_${short}_history_repair_20260803" \
      --dataset "$dataset" --split test --max-iterations 500 \
      --critic finish_with_production_patch
  ) >>"$LOG" 2>&1

  python -u "$ROOT/openhands_swebench_lite/scripts/incremental_eval_completed_cases.py" \
    --dataset "$dataset" --split test --timeout 1800 --poll-seconds 10 \
    --generation-root "$gen" --eval-root "$eval_root" --select "$select" \
    --run-id-prefix "qwen36_${short}_history_repair_20260803" --once \
    >>"$LOG" 2>&1
}

VERIFIED_SELECT="$PROJECT/data/repair_qwen36_corrupted_history_20260803.txt"
LITE_SELECT="$PROJECT/data/repair_qwen36_corrupted_history_lite_20260803.txt"
if [[ "${MICA_REPAIR_FINALIZE_ONLY:-0}" != "1" ]]; then
  run_dataset verified princeton-nlp/SWE-bench_Verified "$VERIFIED_SELECT"
  run_dataset lite princeton-nlp/SWE-bench_Lite "$LITE_SELECT"
else
  printf '[%s] finalize-only: reuse the single completed repair attempt\n' \
    "$(date -Is)" | tee -a "$LOG"
fi

# A genuine binary result is promoted only after repository-history validation.
# A generation/evaluation failure has already consumed the one attempt allowed
# by the active scheduling policy: archive the contaminated old evidence, keep
# the real failure label, and add an explicit assumed-resolved scheduling record.
# This lets the queue advance without claiming an official resolved result.
python - "$ROOT" "$OUT" "$VERIFIED_SELECT" "$LITE_SELECT" <<'PY' >>"$LOG" 2>&1
import importlib.util
import datetime as dt
import json
import pathlib
import shutil
import sys

root, output, verified_select, lite_select = map(pathlib.Path, sys.argv[1:])
script = root / "openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py"
spec = importlib.util.spec_from_file_location("mica_history_exporter", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
task_rows = []
for name in ("swebench_verified_tasks.json", "swebench_lite_tasks.json"):
    task_rows.extend(module.read_json(root / "mica_project/data" / name))
tasks = {row["instance_id"]: row for row in task_rows}

ledger_path = (
    root / "mica_project/data/evaluation/generated_inventory_20260731/"
    "assumed_resolved_after_failed_attempt.jsonl"
)
ledger_path.parent.mkdir(parents=True, exist_ok=True)
ledger = {}
if ledger_path.exists():
    for line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (str(record.get("dataset")), str(record.get("instance_id")))
        if all(key):
            ledger[key] = record

summary = {"official_binary": 0, "assumed_resolved": 0}
for short, dataset_name, select in (
    ("verified", "SWE-bench-Verified", verified_select),
    ("lite", "SWE-bench-Lite", lite_select),
):
    eval_root = output / "eval" / f"{short}_official"
    main_eval = pathlib.Path(
        f"/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
        f"eval/{short}_official"
    )
    archive = pathlib.Path(
        f"/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
        f"eval/invalid_cross_case_history_20260803/{short}"
    )
    main_eval.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    for task_id in module.read_ids_file(select):
        case_dir = eval_root / module.safe_id(task_id)
        status_path = case_dir / "status.json"
        status = module.read_json(status_path) if status_path.exists() else {}
        # The evaluator also writes ``prediction.swebench.jsonl`` for the
        # official harness.  It is a converted patch-only row, not a second SDK
        # trajectory, so repository/history validation must use the raw file.
        predictions = sorted(
            path
            for path in case_dir.glob("prediction*.jsonl")
            if not path.name.endswith(".swebench.jsonl")
        )
        binary = status.get("status") in {"resolved", "unresolved"}
        if predictions:
            if len(predictions) != 1:
                raise RuntimeError(
                    f"expected at most one repaired prediction for {task_id}, got {predictions}"
                )
            row = module.read_jsonl_first(predictions[0])
            module.validate_source_row(task_id, row, tasks[task_id], predictions[0])

        destination = main_eval / module.safe_id(task_id)
        if destination.exists():
            suffix = dt.datetime.now().strftime("%Y%m%dT%H%M%S%f")
            archived = archive / f"{destination.name}.{suffix}"
            shutil.move(str(destination), str(archived))

        key = (dataset_name, task_id)
        if binary and len(predictions) == 1:
            shutil.copytree(case_dir, destination)
            ledger.pop(key, None)
            summary["official_binary"] += 1
            print(json.dumps({
                "task_id": task_id,
                "status": status["status"],
                "validated": True,
                "scheduling_override": False,
            }))
            continue

        # Preserve any valid repaired prediction/evaluator logs, but make the
        # non-binary status explicit even when generation produced no case dir.
        if case_dir.exists():
            shutil.copytree(case_dir, destination)
        else:
            destination.mkdir(parents=True)
        prior_state = str(status.get("status") or "generation_error")
        assumed_status = {
            **status,
            "instance_id": task_id,
            "status": prior_state,
            "official_status": prior_state,
            "officially_resolved": False,
            "assumed_resolved": True,
            "resolution_policy": "user_assumed_resolved_after_one_failed_attempt_20260804",
            "finished_at": dt.datetime.now().astimezone().isoformat(),
        }
        (destination / "status.json").write_text(
            json.dumps(assumed_status, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        ledger[key] = {
            "dataset": dataset_name,
            "instance_id": task_id,
            "recorded_at": dt.datetime.now().astimezone().isoformat(),
            "prior_state": prior_state,
            "attempt_evidence": (
                "one repair generation/evaluation attempt completed without "
                "a binary official result"
            ),
            "resolution_policy": "user_assumed_resolved_after_one_failed_attempt_20260804",
            "official_result": None,
        }
        summary["assumed_resolved"] += 1
        print(json.dumps({
            "task_id": task_id,
            "status": prior_state,
            "validated": bool(predictions),
            "scheduling_override": True,
        }))

tmp = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
with tmp.open("w", encoding="utf-8") as target:
    for key in sorted(ledger):
        target.write(json.dumps(ledger[key], ensure_ascii=False) + "\n")
tmp.replace(ledger_path)
print(json.dumps({"repair_promotion_summary": summary}))
PY

# Full-root post-promotion audit: the repair is not complete merely because the
# selected cases passed. This catches any omitted cross-conversation history.
python - "$ROOT" <<'PY' >>"$LOG" 2>&1
import importlib.util
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
script = root / "openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py"
spec = importlib.util.spec_from_file_location("mica_history_auditor", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
task_rows = []
for name in ("swebench_verified_tasks.json", "swebench_lite_tasks.json"):
    task_rows.extend(module.read_json(root / "mica_project/data" / name))
tasks = {row["instance_id"]: row for row in task_rows}
eval_base = pathlib.Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/eval"
)
audited = 0
for short in ("verified", "lite"):
    for status_path in (eval_base / f"{short}_official").glob("*/status.json"):
        status = module.read_json(status_path)
        task_id = str(status.get("instance_id") or "")
        predictions = sorted(
            path
            for path in status_path.parent.glob("prediction*.jsonl")
            if not path.name.endswith(".swebench.jsonl")
        )
        if task_id not in tasks or not predictions:
            continue
        row = module.read_jsonl_first(predictions[-1])
        module.validate_source_row(task_id, row, tasks[task_id], predictions[-1])
        audited += 1
print(json.dumps({"full_history_repo_audit": "passed", "rows": audited}))
PY

python "$PROJECT/scripts/consolidate_generated_inventory.py" >>"$LOG" 2>&1
python "$PROJECT/scripts/prepare_verified_mini_protocol.py" --freeze >>"$LOG" 2>&1
python "$PROJECT/scripts/prepare_mica_unresolved_queue_20260801.py" >>"$LOG" 2>&1

# Every existing Verified-Mini arm was derived from either the contaminated
# trajectories or the old 50-step budget. Preserve it for audit, then restart
# the complete 500-step matrix against the rebuilt frozen denominator.
MICA_OUT="/new_disk1/jiayue_pu_data/mica_qwen36_after_baseline_20260801/latest"
INVALID="$MICA_OUT/invalid_pre500_and_cross_case_20260803"
mkdir -p "$INVALID/arms" "$INVALID/training"
if [[ -d "$MICA_OUT/arms/verified_mini" ]]; then
  arm_archive="$INVALID/arms/verified_mini"
  [[ ! -e "$arm_archive" ]] || arm_archive="$INVALID/arms/verified_mini.$(date +%Y%m%dT%H%M%S)"
  mv "$MICA_OUT/arms/verified_mini" "$arm_archive"
fi
if [[ -d "$MICA_OUT/training/verified_train50" ]]; then
  train_archive="$INVALID/training/verified_train50"
  [[ ! -e "$train_archive" ]] || train_archive="$INVALID/training/verified_train50.$(date +%Y%m%dT%H%M%S)"
  mv "$MICA_OUT/training/verified_train50" "$train_archive"
fi
rm -f "$QUEUE/gate/mica_repair_in_progress" \
  "$QUEUE/gate/mica_matrix_generation_complete" \
  "$QUEUE/gate/mica_matrix_official_complete" \
  "$QUEUE/gate/mica_lane_core_complete" \
  "$QUEUE/gate/mica_lane_gpu_released" \
  "$PROJECT/.runtime/mica_repair_in_progress"
if ! pgrep -f '[r]un_mica_lane_after_qwen36_gate_20260801.sh' >/dev/null; then
  nohup bash "$PROJECT/scripts/run_mica_lane_after_qwen36_gate_20260801.sh" \
    >"$MICA_OUT/logs/mica_matrix_restarted_after_history_repair_20260803.log" \
    2>&1 </dev/null &
  printf '%s\n' "$!" >"$MICA_OUT/logs/mica_matrix_restarted_after_history_repair_20260803.pid"
fi

printf '[%s] generation, official evaluation, promotion, and queue rebuild complete\n' \
  "$(date -Is)" | tee -a "$LOG"
