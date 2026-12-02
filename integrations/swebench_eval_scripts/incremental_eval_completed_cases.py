#!/usr/bin/env python3
"""Incrementally evaluate completed official OpenHands SWE-bench generations.

The OpenHands iterative runner appends each finished case to
``output.critic_attempt_*.jsonl`` immediately, but materializes the aggregate
``output.jsonl`` only after the whole selection finishes.  Watch both forms so
large full-set runs receive official verdicts as cases finish.  Error rows are
recorded as generation failures and are never sent to SWE-bench evaluation.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "official_benchmarks/sources/openhands-benchmarks"
BASELINE = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299"
RECOVERY_CHUNKS = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery_chunks"
RECOVERY_FULL = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_recovery"
EVAL_ROOT = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_incremental_eval"
SELECT = ROOT / "openhands_swebench_lite/config/swebench_lite_test_299_exclude_missing_sphinx8627.txt"
DOCKER_HOST = os.environ.get("SWE_EVAL_DOCKER_HOST", "unix:///tmp/xdg-run-1016/docker.sock")
XDG_RUNTIME_DIR = os.environ.get("SWE_EVAL_XDG_RUNTIME_DIR", "/tmp/xdg-run-1016")
ASSUMED_RESOLVED_LEDGER = (
    ROOT
    / "mica_project/data/evaluation/generated_inventory_20260731/"
    "assumed_resolved_after_failed_attempt.jsonl"
)
OFFICIAL_EVAL_LOCK = Path(
    os.environ.get("SWE_OFFICIAL_EVAL_LOCK", "/tmp/mica-swebench-official-eval.lock")
)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def output_dirs(roots: list[Path] | None = None) -> list[Path]:
    roots = roots or [BASELINE, RECOVERY_CHUNKS, RECOVERY_FULL]
    outputs: list[Path] = []
    for root in roots:
        if root.exists():
            outputs.extend(root.rglob("output.jsonl"))
            outputs.extend(root.rglob("output.critic_attempt_*.jsonl"))
    run_dirs = {path.parent for path in outputs}
    return sorted(
        run_dirs,
        key=lambda path: max(
            candidate.stat().st_mtime
            for candidate in path.glob("output*.jsonl")
        ),
    )


def completed_rows(run_dir: Path) -> list[dict[str, Any]]:
    """Return one non-error generation row per case, including live attempts."""
    rows_by_id: dict[str, dict[str, Any]] = {}
    paths = sorted(run_dir.glob("output.critic_attempt_*.jsonl"))
    final = run_dir / "output.jsonl"
    if final.exists():
        paths.append(final)
    for path in paths:
        for row in read_jsonl(path):
            instance_id = row.get("instance_id")
            if isinstance(instance_id, str) and not row.get("error"):
                rows_by_id[instance_id] = row
    return list(rows_by_id.values())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            rows.append({"_invalid_json": str(exc), "_raw": line[:500]})
    return rows


def read_selected() -> set[str]:
    return {line.strip() for line in SELECT.read_text().splitlines() if line.strip()}


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def env() -> dict[str, str]:
    result = os.environ.copy()
    result["DOCKER_HOST"] = DOCKER_HOST
    result["XDG_RUNTIME_DIR"] = XDG_RUNTIME_DIR
    result["DOCKER_CLIENT_TIMEOUT"] = "300"
    result["COMPOSE_HTTP_TIMEOUT"] = "300"
    result["OPENHANDS_SUPPRESS_BANNER"] = "1"
    result["PYTHONPATH"] = str(OFFICIAL)
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        result.pop(key, None)
    return result


def patch_text(row: dict[str, Any]) -> str:
    test_result = row.get("test_result")
    if isinstance(test_result, dict) and isinstance(test_result.get("git_patch"), str):
        return test_result["git_patch"]
    for key in ("model_patch", "git_patch", "patch", "diff"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def filtered_patch_text(row: dict[str, Any]) -> str:
    patch = patch_text(row)
    if not patch:
        return ""
    helper = (
        "from benchmarks.swebench import constants; "
        "from benchmarks.utils.patch_utils import remove_files_from_patch; "
        "import sys; "
        "print(remove_files_from_patch(sys.stdin.read(), constants.SETUP_FILES_TO_REMOVE), end='')"
    )
    proc = subprocess.run(
        [str(OFFICIAL / ".venv/bin/python"), "-c", helper],
        cwd=OFFICIAL,
        env=env(),
        input=patch,
        text=True,
        capture_output=True,
        timeout=60,
    )
    return proc.stdout if proc.returncode == 0 else patch


def report_resolved(report: Path, instance_id: str) -> str:
    # The official harness writes a durable per-instance verdict before its
    # multiprocessing/Docker cleanup finishes. Recover that verdict when the
    # aggregate report has not yet been moved into place.
    candidate = report
    if not candidate.exists():
        nested = sorted(
            report.parent.glob("logs/run_evaluation/*/*/*/report.json"),
            key=lambda path: path.stat().st_mtime,
        )
        if not nested:
            return "report_missing"
        candidate = nested[-1]
    try:
        data = json.loads(candidate.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return "report_invalid_json"
    per_instance = data.get(instance_id)
    if isinstance(per_instance, dict) and isinstance(per_instance.get("resolved"), bool):
        return "resolved" if per_instance["resolved"] else "unresolved"
    resolved = set(data.get("resolved_ids", []) or [])
    unresolved = set(data.get("unresolved_ids", []) or [])
    errors = set(data.get("error_ids", []) or [])
    empty = set(data.get("empty_patch_ids", []) or [])
    ids = resolved | unresolved | errors
    if instance_id in resolved:
        return "resolved"
    if instance_id in unresolved:
        return "unresolved"
    # Some official harness versions emit aggregate counts instead of ID lists.
    if data.get("resolved", 0) and not resolved:
        return "resolved"
    if data.get("unresolved", 0) or data.get("skipped_empty_patch"):
        return "unresolved"
    if resolved:
        return "resolved"
    if unresolved:
        return "unresolved"
    if errors:
        return "eval_error"
    if empty:
        return "unresolved"
    return f"unknown_report_ids={sorted(ids)}"


def write_status(status_path: Path, row: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")


def is_assumed_resolved(dataset: str, instance_id: str, run_id_prefix: str) -> bool:
    # The historical ledger is a Qwen3.6-baseline scheduling override.  Case
    # IDs repeat across model baselines, so applying it globally would skip the
    # same case before Qwen3.5 (or a later model) receives its own attempt.
    if "qwen36" not in run_id_prefix.lower():
        return False
    dataset_name = {
        "princeton-nlp/SWE-bench_Lite": "SWE-bench-Lite",
        "princeton-nlp/SWE-bench_Verified": "SWE-bench-Verified",
    }.get(dataset, dataset)
    for record in read_jsonl(ASSUMED_RESOLVED_LEDGER):
        if (
            record.get("dataset") == dataset_name
            and record.get("instance_id") == instance_id
        ):
            return True
    return False


def evaluate_one(
    run_dir: Path,
    row: dict[str, Any],
    dataset: str,
    split: str,
    timeout: int,
    run_id_prefix: str,
    failed_attempt_policy: str,
) -> None:
    instance_id = row.get("instance_id")
    if not isinstance(instance_id, str):
        return
    if is_assumed_resolved(dataset, instance_id, run_id_prefix):
        return
    case_dir = EVAL_ROOT / safe_id(instance_id)
    status_path = case_dir / "status.json"
    report_path = case_dir / "prediction.report.json"
    existing_status: str | None = None
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text())
            existing_status = status.get("status")
            if status.get("status") == "running":
                started_at = status.get("started_at")
                try:
                    age = (datetime.now() - datetime.strptime(started_at, "%Y-%m-%d %H:%M:%S")).total_seconds()
                except (TypeError, ValueError):
                    age = timeout + 901
                if age <= timeout + 900:
                    return
            if status.get("status") in {"resolved", "unresolved", "assumed_resolved"}:
                return
        except Exception:
            pass
    if report_path.exists():
        if existing_status in {"empty_patch", "filtered_empty_patch_no_eval", "eval_retry_pending", "eval_error", "eval_command_failed"}:
            backup_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
            for name in ("prediction.report.json", "prediction.swebench.jsonl", "prediction.jsonl", "status.json"):
                path = case_dir / name
                if path.exists():
                    path.rename(case_dir / f"{name}.retry_backup_{backup_suffix}")
        else:
            return

    case_dir.mkdir(parents=True, exist_ok=True)
    filtered_patch = filtered_patch_text(row)
    if not filtered_patch.strip():
        # A completed generation with no production patch cannot resolve a
        # SWE-bench case.  The official harness has the same empty-prediction
        # semantics, so materialize the binary verdict instead of leaving it
        # permanently pending.
        write_status(
            status_path,
            {
                "instance_id": instance_id,
                "source_run_dir": str(run_dir),
                "status": "unresolved",
                "official_status": "unresolved",
                "officially_resolved": False,
                "assumed_resolved": False,
                "resolution_policy": "official_empty_patch_semantics",
                "finished_at": now(),
            },
        )
        return
    prediction = case_dir / "prediction.jsonl"
    prediction.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    run_id = f"{run_id_prefix}_{safe_id(instance_id)}"
    log_path = case_dir / "eval.log"
    cmd = [
        str(OFFICIAL / ".venv/bin/python"),
        "-m",
        "benchmarks.swebench.eval_infer",
        str(prediction),
        "--dataset",
        dataset,
        "--split",
        split,
        "--run-id",
        run_id,
        "--no-modal",
        "--workers",
        "1",
        "--timeout",
        str(timeout),
    ]
    OFFICIAL_EVAL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with OFFICIAL_EVAL_LOCK.open("a+", encoding="utf-8") as lock_file:
        # Official SWE-bench evaluation mutates Docker containers/images.  A
        # single host-wide evaluator avoids cross-arm patch/container races;
        # generation remains fully parallel on all GPUs.
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        write_status(
            status_path,
            {
                "instance_id": instance_id,
                "source_run_dir": str(run_dir),
                "prediction_jsonl": str(prediction),
                "status": "running",
                "started_at": now(),
                "evaluation_lock": str(OFFICIAL_EVAL_LOCK),
            },
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"[{now()}] command={' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=OFFICIAL,
                env=env(),
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            timed_out = False
            completed_report_seen_at: float | None = None
            deadline = time.monotonic() + timeout + 900
            while True:
                returncode = proc.poll()
                if returncode is not None:
                    break
                if report_resolved(report_path, instance_id) in {"resolved", "unresolved"}:
                    completed_report_seen_at = completed_report_seen_at or time.monotonic()
                    if time.monotonic() - completed_report_seen_at >= 60:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            returncode = proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            returncode = proc.wait()
                        break
                if time.monotonic() >= deadline:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        returncode = proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        returncode = proc.wait()
                    break
                time.sleep(5)
    official_result = report_resolved(report_path, instance_id)
    result = (
        official_result
        if official_result in {"resolved", "unresolved"}
        else ("eval_timeout" if timed_out else "eval_command_failed")
    )
    assumed_resolved = False
    if result not in {"resolved", "unresolved"} and failed_attempt_policy == "assume-resolved":
        assumed_resolved = True
        result = "assumed_resolved"
    write_status(
        status_path,
        {
            "instance_id": instance_id,
            "source_run_dir": str(run_dir),
            "prediction_jsonl": str(prediction),
            "report_json": str(report_path),
            "status": result,
            "official_status": official_result,
            "officially_resolved": official_result == "resolved",
            "assumed_resolved": assumed_resolved,
            "resolution_policy": (
                "user_assumed_resolved_after_one_failed_evaluation_attempt_20260802"
                if assumed_resolved
                else "official_swebench_evaluation"
            ),
            "returncode": returncode,
            "finished_at": now(),
        },
    )
    print(f"[{now()}] eval_done instance_id={instance_id} status={result} rc={returncode}", flush=True)


def record_generation_errors(run_dir: Path) -> None:
    errors_dir = EVAL_ROOT / "_generation_errors"
    errors_dir.mkdir(parents=True, exist_ok=True)
    for row in read_jsonl(run_dir / "output_errors.jsonl"):
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str):
            continue
        status_path = errors_dir / f"{safe_id(instance_id)}.json"
        if status_path.exists():
            continue
        write_status(
            status_path,
            {
                "instance_id": instance_id,
                "status": "generation_failed_no_eval",
                "error": str(row.get("error", ""))[:2000],
                "recorded_at": now(),
            },
        )


def summarize_once(run_dirs: list[Path]) -> str:
    selected = read_selected()
    output_rows = [
        row
        for run_dir in run_dirs
        for row in completed_rows(run_dir)
        if row.get("instance_id") in selected
    ]
    completed_ids = {row["instance_id"] for row in output_rows if isinstance(row.get("instance_id"), str)}
    status_files = list(EVAL_ROOT.glob("*/status.json"))
    statuses: dict[str, int] = {}
    for path in status_files:
        try:
            status = json.loads(path.read_text()).get("status", "unknown")
        except Exception:
            status = "unknown"
        statuses[status] = statuses.get(status, 0) + 1
    gen_errors = list((EVAL_ROOT / "_generation_errors").glob("*.json")) if (EVAL_ROOT / "_generation_errors").exists() else []
    return (
        f"incremental_eval completed_generation={len(completed_ids)}/{len(selected)} "
        f"eval_statuses={statuses} generation_errors_recorded={len(gen_errors)}"
    )


def main() -> int:
    global EVAL_ROOT, SELECT

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--generation-root", action="append")
    parser.add_argument("--eval-root")
    parser.add_argument("--select")
    parser.add_argument("--run-id-prefix", default="mica_qwen36_299_inc")
    parser.add_argument(
        "--failed-attempt-policy",
        choices=("retry", "assume-resolved"),
        default="retry",
        help="After one non-binary evaluation result, retry or record an auditable scheduling override.",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    roots = [Path(path).resolve() for path in args.generation_root] if args.generation_root else None
    if args.eval_root:
        EVAL_ROOT = Path(args.eval_root).resolve()
    if args.select:
        SELECT = Path(args.select).resolve()

    while True:
        run_dirs = output_dirs(roots)
        if not run_dirs:
            print(f"[{now()}] waiting_for_generation_output", flush=True)
        else:
            if not args.summary_only:
                selected = read_selected()
                for run_dir in run_dirs:
                    record_generation_errors(run_dir)
                    for row in completed_rows(run_dir):
                        if row.get("instance_id") not in selected:
                            continue
                        evaluate_one(
                            run_dir,
                            row,
                            args.dataset,
                            args.split,
                            args.timeout,
                            args.run_id_prefix,
                            args.failed_attempt_policy,
                        )
            print(f"[{now()}] {summarize_once(run_dirs)}", flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
