#!/usr/bin/env python3
"""Hourly experiment monitor for MICA evaluation runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            rows.append({"_parse_error": f"{type(exc).__name__}: {exc}", "_raw": line[:500]})
    return rows


def run_cmd(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return proc.stdout.strip()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def list_runs(root: Path, patterns: list[str], limit: int) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        found.extend(p for p in root.glob(pattern) if p.is_dir())
    found = sorted(set(found), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[:limit]


def summarize_result_row(row: dict) -> str:
    task_id = row.get("task_id", "<unknown>")
    success = row.get("final_success")
    reason = row.get("final_failure_reason")
    ca_failed = row.get("ca_failed")
    rounds = row.get("rounds") or []
    elapsed = sum(float(r.get("elapsed_s") or 0) for r in rounds if isinstance(r, dict))
    injections = sum(int(r.get("stepwise_principle_injections") or 0) for r in rounds if isinstance(r, dict))
    principles: list[str] = []
    for round_row in rounds:
        if not isinstance(round_row, dict):
            continue
        for name in round_row.get("stepwise_principles") or []:
            if name not in principles:
                principles.append(str(name))
    bits = [
        f"`{task_id}`",
        f"success={success}",
        f"reason={reason}",
        f"ca_failed={ca_failed}",
        f"rounds={len(rounds)}",
        f"elapsed_s={elapsed:.1f}",
    ]
    if injections:
        bits.append(f"injections={injections}")
        bits.append("principles=" + ", ".join(f"`{p}`" for p in principles[:6]))
    return " | ".join(bits)


def summarize_run(run_dir: Path, max_cases: int) -> list[str]:
    lines: list[str] = []
    summary_path = run_dir / "summary.json"
    results_path = run_dir / "results.jsonl"
    summary = read_json(summary_path) if summary_path.exists() else {}
    rows = read_jsonl(results_path)

    lines.append(f"### `{run_dir}`")
    if summary:
        lines.append(
            "- summary: "
            f"n_total={summary.get('n_total')}, "
            f"n_success={summary.get('n_success')}, "
            f"n_ca_failed={summary.get('n_ca_failed')}, "
            f"success_rate={summary.get('success_rate')}, "
            f"max_rounds={summary.get('max_rounds')}"
        )
    else:
        lines.append("- summary: missing")

    lines.append(f"- results rows: {len(rows)}")
    if rows:
        failures = [
            row
            for row in rows
            if row.get("final_success") is False or row.get("ca_failed") or row.get("final_failure_reason")
        ]
        lines.append(f"- failed/problem cases: {len(failures)}")
        for row in failures[-max_cases:]:
            lines.append(f"  - {summarize_result_row(row)}")
        lines.append("- latest cases:")
        for row in rows[-max_cases:]:
            lines.append(f"  - {summarize_result_row(row)}")
    elif results_path.exists():
        lines.append("- warning: results file exists but has no parsed rows")
    else:
        lines.append("- warning: results.jsonl missing")
    return lines


def snapshot(args: argparse.Namespace) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    eval_root = Path(args.eval_root)
    patterns = args.pattern or ["ca_rewind_*"]
    runs = list_runs(eval_root, patterns, args.limit)
    lines = [f"## Monitor Snapshot - {now}", ""]

    proc_cmd = ["bash", "-lc", "ps -eo pid,etime,cmd | grep -E 'run_ca_rewind_loop|python3 scripts|openhands' | grep -v grep || true"]
    proc_out = run_cmd(proc_cmd)
    lines.append("### Running Processes")
    lines.append("```text")
    lines.append(proc_out or "<none>")
    lines.append("```")
    lines.append("")

    lines.append("### Recent Runs")
    if not runs:
        lines.append("- no matching run directories found")
    for run_dir in runs:
        lines.extend(summarize_run(run_dir, args.max_cases))
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", default="data/evaluation")
    parser.add_argument("--pattern", action="append", help="glob under eval root; can be repeated")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-cases", type=int, default=5)
    parser.add_argument("--interval", type=int, default=3600)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--output", default="logs/hourly_experiment_monitor.md")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    while True:
        text = snapshot(args)
        with output.open("a", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
        print(text, flush=True)
        if args.once:
            return 0
        time.sleep(max(60, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
