#!/usr/bin/env python3
"""Monitor official MICA SWE-bench experiment reports every 30 minutes."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_REPORT_GLOB = "mica-*.official_available298_ns_swebench_cgroupnone*20260716*.json"
INVALID_MARKERS = ("_0018", "_0028")


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


def run_cmd(cmd: str) -> str:
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return proc.stdout.strip()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def find_case_report(log_root: Path, experiment: str, task_id: str) -> Path | None:
    if not log_root.exists():
        return None
    matches = sorted(log_root.glob(f"official_available298_ns_swebench_cgroupnone*/*{experiment}*/{task_id}/report.json"))
    return matches[-1] if matches else None


def find_case_log(log_root: Path, experiment: str, task_id: str) -> Path | None:
    if not log_root.exists():
        return None
    matches = sorted(log_root.glob(f"official_available298_ns_swebench_cgroupnone*/*{experiment}*/{task_id}/run_instance.log"))
    return matches[-1] if matches else None


def parse_case_report(path: Path | None, task_id: str) -> str:
    if path is None:
        return "case_report=missing"
    data = read_json(path)
    row = data.get(task_id)
    if not isinstance(row, dict):
        return f"case_report=parse_issue path={path}"
    tests = row.get("tests_status") or {}
    fail_to_pass = tests.get("FAIL_TO_PASS") or {}
    pass_to_pass = tests.get("PASS_TO_PASS") or {}
    ftp_fail = len(fail_to_pass.get("failure") or [])
    ftp_ok = len(fail_to_pass.get("success") or [])
    ptp_fail = len(pass_to_pass.get("failure") or [])
    ptp_ok = len(pass_to_pass.get("success") or [])
    return (
        f"resolved={row.get('resolved')} "
        f"patch_applied={row.get('patch_successfully_applied')} "
        f"F2P={ftp_ok}ok/{ftp_fail}fail "
        f"P2P={ptp_ok}ok/{ptp_fail}fail "
        f"path={path}"
    )


def tail_suspicious_lines(path: Path | None, max_lines: int = 4) -> list[str]:
    if path is None or not path.exists():
        return []
    needles = ("error", "failed", "traceback", "does not exist", "assuming -r", "timeout", "exception")
    lines = path.read_text(errors="replace").splitlines()
    hits = [line.strip() for line in lines if any(n in line.lower() for n in needles)]
    return hits[-max_lines:]


def summarize_report(path: Path, project_root: Path, max_cases: int) -> list[str]:
    data = read_json(path)
    experiment = path.name.split(".", 1)[0]
    log_root = project_root / "logs" / "run_evaluation"
    completed_ids = list(data.get("completed_ids") or [])
    resolved_ids = list(data.get("resolved_ids") or [])
    unresolved_ids = list(data.get("unresolved_ids") or [])
    error_ids = list(data.get("error_ids") or [])
    empty_ids = list(data.get("empty_patch_ids") or [])
    missing_case_reports = []
    for task_id in completed_ids[-20:]:
        if find_case_report(log_root, experiment, task_id) is None:
            missing_case_reports.append(task_id)

    lines = [f"### {experiment}"]
    lines.append(
        "- report: "
        f"{path.name} | mtime={datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')} | "
        f"completed={data.get('completed_instances')} resolved={data.get('resolved_instances')} "
        f"unresolved={data.get('unresolved_instances')} empty={data.get('empty_patch_instances')} "
        f"errors={data.get('error_instances')}"
    )
    if data.get("manual_report_note"):
        lines.append(f"- note: {data.get('manual_report_note')}")
    if error_ids:
        lines.append("- error cases:")
        for task_id in error_ids[:max_cases]:
            case_log = find_case_log(log_root, experiment, task_id)
            lines.append(f"  - {task_id} | log={case_log or 'missing'}")
            for hit in tail_suspicious_lines(case_log):
                lines.append(f"    suspicious: {hit[:240]}")
    if missing_case_reports:
        lines.append("- warning: recent completed ids missing case report: " + ", ".join(missing_case_reports[:max_cases]))

    sample: list[tuple[str, str]] = []
    sample.extend(("unresolved", task_id) for task_id in unresolved_ids[-max_cases:])
    sample.extend(("resolved", task_id) for task_id in resolved_ids[-max_cases:])
    if not sample:
        sample.extend(("completed", task_id) for task_id in completed_ids[-max_cases:])
    lines.append("- sampled cases:")
    if not sample:
        lines.append("  - no completed cases; empty_patch_count=" + str(len(empty_ids)))
    for label, task_id in sample[: max_cases * 2]:
        report = find_case_report(log_root, experiment, task_id)
        lines.append(f"  - [{label}] {task_id} | {parse_case_report(report, task_id)}")
    return lines


def snapshot(args: argparse.Namespace) -> str:
    project_root = Path(args.project_root).resolve()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    reports = [
        p
        for p in sorted(project_root.glob(args.report_glob), key=lambda item: item.stat().st_mtime, reverse=True)
        if not any(marker in p.name for marker in INVALID_MARKERS)
    ]
    lines = [f"## Official experiment monitor - {now}", ""]

    lines.append("### Processes")
    proc = run_cmd(
        "ps -eo pid,etime,pcpu,pmem,cmd | "
        "grep -E 'run_official_harness|swebench|run_evaluation|collect_trajectories|vllm serve' | grep -v grep || true"
    )
    lines.append("```text")
    lines.append(proc or "<none>")
    lines.append("```")
    lines.append("")

    summary = project_root / "data/evaluation/official_full300_main_rerun_20260715_185833/official_available298_summary_20260716.tsv"
    if summary.exists():
        lines.append("### Summary TSV")
        lines.append("```text")
        lines.extend(summary.read_text(encoding="utf-8", errors="replace").strip().splitlines())
        lines.append("```")
        lines.append("")

    lines.append("### Reports")
    if not reports:
        lines.append(f"- no reports matched {args.report_glob}")
    for report in reports[: args.limit]:
        lines.extend(summarize_report(report, project_root, args.max_cases))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--report-glob", default=DEFAULT_REPORT_GLOB)
    parser.add_argument("--output", default="logs/official_experiment_monitor_30m.md")
    parser.add_argument("--interval", type=int, default=1800)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-cases", type=int, default=3)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    output = project_root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    while True:
        text = snapshot(args)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(text)
            handle.write("\n")
        print(text, flush=True)
        if args.once:
            return 0
        time.sleep(max(60, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
