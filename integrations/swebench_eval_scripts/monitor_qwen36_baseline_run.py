#!/usr/bin/env python3
"""Monitor the Qwen3.6 SWE-bench Lite baseline pipeline.

The monitor is intentionally read-only. It records progress, current-case
diagnostics, Docker state, and final evaluation artifacts for the CA Rewind
precondition run.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "openhands_swebench_lite" / "runs"
DEFAULT_RUN_ID = "qwen36_baseline_pre_ca_rewind_20260716_1820"


def sh(cmd: list[str], timeout: int = 30, env: dict[str, str] | None = None) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (proc.stdout + proc.stderr).strip()
        return out if out else f"rc={proc.returncode}"
    except Exception as exc:
        return f"ERROR running {' '.join(cmd)}: {exc}"


def docker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
    env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    return env


def read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def tail(path: Path, n: int = 40) -> str:
    lines = read_lines(path)
    return "\n".join(lines[-n:]) if lines else "missing"


def pct(num: int, den: int) -> str:
    if den <= 0:
        return "n/a"
    return f"{num / den * 100:.2f}% ({num}/{den})"


def queue_totals() -> tuple[int, int]:
    queue = RUNS / "queues" / "swebench_lite_300_queue.jsonl"
    total = runnable = 0
    for line in read_lines(queue):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        total += 1
        if row.get("eval_image_available"):
            runnable += 1
    return total, runnable


def queue_progress(run_id: str) -> tuple[str, str | None]:
    progress = RUNS / "queue_logs" / f"qwen36_officialdocker_{run_id}" / "progress.log"
    lines = [line.strip() for line in read_lines(progress) if line.strip()]
    starts: list[str] = []
    closed: set[str] = set()
    done = failed = skipped = 0
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        event = parts[1].rstrip("]")
        if event == "START" and len(parts) >= 3:
            starts.append(parts[2])
        elif event == "DONE" and len(parts) >= 3:
            done += 1
            closed.add(parts[2])
        elif event == "FAIL" and len(parts) >= 4:
            failed += 1
            closed.add(parts[3])
        elif event == "SKIP" and len(parts) >= 4:
            skipped += 1
            closed.add(parts[3])
    open_case = starts[-1] if starts and starts[-1] not in closed else None
    last = lines[-1] if lines else "missing"
    return (
        f"queue_progress starts={len(starts)} done={done} failed={failed} "
        f"skipped={skipped} current={open_case or '-'} last={last}",
        open_case,
    )


def predictions_summary(run_id: str) -> str:
    path = RUNS / "predictions" / f"qwen36_openhands_officialdocker_{run_id}.jsonl"
    rows: dict[str, dict] = {}
    for line in read_lines(path):
        if line.strip():
            try:
                row = json.loads(line)
            except Exception:
                continue
            rows[row.get("instance_id", f"bad-{len(rows)}")] = row
    counts: dict[str, int] = {}
    for row in rows.values():
        status = str(row.get("generation_status", ""))
        counts[status] = counts.get(status, 0) + 1
    total_cases, runnable_cases = queue_totals()
    completed = counts.get("completed", 0)
    generated = len(rows)
    zero_patch_completed = sum(
        1
        for row in rows.values()
        if row.get("generation_status") == "completed" and not row.get("model_patch")
    )
    generation_success = pct(completed, generated)
    generation_coverage = pct(completed, runnable_cases)
    return (
        f"predictions file={path} unique={generated} counts={counts}\n"
        f"generation_success_rate={generation_success} "
        f"generation_coverage_of_runnable={generation_coverage} "
        f"queue_total={total_cases} runnable_with_images={runnable_cases} "
        f"zero_patch_completed={zero_patch_completed}"
    )


def final_results_summary(run_id: str) -> str:
    result_dir = RUNS / "baseline_results" / run_id
    summary = result_dir / "summary.json"
    if summary.exists():
        text = summary.read_text(encoding="utf-8", errors="replace")
        try:
            data = json.loads(text)
        except Exception:
            return "baseline_summary:\n" + text
        resolved = int(data.get("resolved_count", 0))
        submitted = int(data.get("submitted_count", 0))
        unresolved = int(data.get("unresolved_count", 0))
        success_rate = pct(resolved, submitted)
        return (
            f"task_success_rate_resolved={success_rate} "
            f"unresolved={unresolved}\n"
            "baseline_summary:\n"
            + json.dumps(data, indent=2, sort_keys=True)
        )
    resolved = result_dir / "resolved_cases.txt"
    unresolved = result_dir / "unresolved_cases.txt"
    if resolved.exists() and unresolved.exists():
        resolved_count = len([line for line in read_lines(resolved) if line.strip()])
        unresolved_count = len([line for line in read_lines(unresolved) if line.strip()])
        submitted = resolved_count + unresolved_count
        return (
            f"task_success_rate_resolved={pct(resolved_count, submitted)} "
            f"unresolved={unresolved_count} summary=False"
        )
    return (
        f"task_success_rate_resolved=pending_until_evaluation "
        f"baseline_results pending summary={summary.exists()} "
        f"resolved_file={resolved.exists()} unresolved_file={unresolved.exists()}"
    )


def current_case_diagnostics(run_id: str, instance_id: str | None) -> str:
    if not instance_id:
        return "current_case=none"
    parts = [f"current_case={instance_id}"]
    stdout = RUNS / "queue_logs" / f"qwen36_officialdocker_{run_id}" / f"{instance_id}.stdout.log"
    parts.append(f"stdout_log={stdout}")
    parts.append(tail(stdout, 30))

    gen_dir = RUNS / "generation_logs" / instance_id
    gen_logs = sorted(gen_dir.glob("openhands_*.log")) if gen_dir.exists() else []
    if gen_logs:
        gen_log = gen_logs[-1]
        parts.append(f"openhands_log={gen_log}")
        patterns = (
            "ERROR|Traceback|RuntimeError|Image build failed|FAILED to start|"
            "Connection refused|No such container|Agent reached maximum iteration|LLM"
        )
        matches = sh(["bash", "-lc", f"rg -n '{patterns}' {gen_log} | tail -n 25 || true"], timeout=20)
        parts.append(matches if matches else "openhands_log_no_error_keywords")
    else:
        parts.append("openhands_log=missing")
    return "\n".join(parts)


def failed_case_diagnostics(run_id: str, limit: int = 10) -> str:
    path = RUNS / "predictions" / f"qwen36_openhands_officialdocker_{run_id}.jsonl"
    failed: list[dict] = []
    for line in read_lines(path):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("generation_status") != "completed":
            failed.append(row)
    if not failed:
        return "failed_generation_cases=none"

    parts = [f"failed_generation_cases={len(failed)} showing_last={min(limit, len(failed))}"]
    patterns = (
        "ERROR|Traceback|RuntimeError|RetryError|RemoteProtocolError|"
        "Connection refused|Server disconnected|timed out|No space|No such container"
    )
    for row in failed[-limit:]:
        instance_id = row.get("instance_id", "unknown")
        status = row.get("generation_status", "unknown")
        log = Path(str(row.get("openhands_log", "")))
        parts.append(f"case={instance_id} status={status} openhands_log={log}")
        if log.exists():
            matches = sh(["bash", "-lc", f"rg -n '{patterns}' {log} | tail -n 20 || true"], timeout=20)
            parts.append(matches if matches else "no_error_keywords")
        else:
            parts.append("openhands_log=missing")
    return "\n".join(parts)


def one_check(run_id: str) -> str:
    pipeline_dir = RUNS / "pipeline_logs" / run_id
    progress_summary, current = queue_progress(run_id)
    sections = [
        f"===== monitor_at={datetime.now().isoformat()} run_id={run_id} =====",
        "pipeline_tail:",
        tail(pipeline_dir / "pipeline.log", 20),
        progress_summary,
        predictions_summary(run_id),
        final_results_summary(run_id),
        "processes:",
        sh(
            [
                "pgrep",
                "-af",
                "run_qwen36_baseline_then_eval|run_qwen36_officialdocker_queue|run_generation_instance.py|openhands.core.main|swebench.harness.run_evaluation|vllm serve",
            ],
            timeout=20,
        ),
        "docker_ps:",
        sh(["docker", "ps", "--format", "table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Image}}"], env=docker_env()),
        "disk:",
        sh(["df", "-h", "/new_disk4/jiayue_pu"], timeout=10),
        "docker_df:",
        sh(["docker", "system", "df"], env=docker_env(), timeout=30),
        "current_case_diagnostics:",
        current_case_diagnostics(run_id, current),
        "failed_case_diagnostics:",
        failed_case_diagnostics(run_id),
    ]
    error_scan = sh(
        [
            "bash",
            "-lc",
            f"rg -n 'FAIL|ERROR|timed out|Traceback|Connection refused|No space|Could not find|Exception' {pipeline_dir} -g '*.log' | tail -n 80 || true",
        ],
        timeout=20,
    )
    sections.extend(["pipeline_error_scan:", error_scan if error_scan else "none"])
    return "\n".join(sections) + "\n"


def main() -> None:
    run_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN_ID
    interval = int(os.environ.get("MONITOR_INTERVAL_SECONDS", "1800"))
    out = RUNS / "monitor_logs" / f"{run_id}_monitor.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with out.open("a", encoding="utf-8") as f:
            f.write(one_check(run_id))
            f.flush()
        time.sleep(interval)


if __name__ == "__main__":
    main()
