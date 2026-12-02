#!/usr/bin/env python3
"""Periodic monitor for OpenHands SWE-bench Lite experiments."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "openhands_swebench_lite" / "runs"
RUNTIME_MANIFEST = RUNS / "runtime_images" / "openhands_runtime_images.jsonl"
RUNTIME_LOG_DIR = RUNS / "runtime_images" / "logs"
MONITOR_DIR = RUNS / "monitor_logs"
MONITOR_LOG = MONITOR_DIR / "qwen36_officialdocker_monitor.log"


def sh(cmd: list[str], timeout: int = 20) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (proc.stdout + proc.stderr).strip()
        return out if out else f"rc={proc.returncode}"
    except Exception as exc:
        return f"ERROR running {' '.join(cmd)}: {exc}"


def load_latest_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["instance_id"]] = row
    return rows


def tail(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return "missing"
    return sh(["tail", "-n", str(lines), str(path)], timeout=10)


def summarize_runtime_manifest() -> tuple[str, list[str]]:
    rows = load_latest_rows(RUNTIME_MANIFEST)
    counts: dict[str, int] = {}
    for row in rows.values():
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    failed = [iid for iid, row in rows.items() if row.get("status") == "failed"]
    built = [iid for iid, row in rows.items() if row.get("status") == "built"]
    sample_pool = failed[-2:] + built[-3:]
    if len(sample_pool) > 4:
        sample_pool = sample_pool[-4:]
    return f"runtime_manifest unique={len(rows)} counts={counts}", sample_pool


def latest_prediction_file() -> Path | None:
    paths = sorted((RUNS / "predictions").glob("qwen36_openhands_officialdocker_*.jsonl"))
    return paths[-1] if paths else None


def summarize_predictions() -> str:
    path = latest_prediction_file()
    if path is None:
        return "predictions=missing"
    rows = load_latest_rows(path)
    counts: dict[str, int] = {}
    for row in rows.values():
        status = row.get("generation_status", "")
        counts[status] = counts.get(status, 0) + 1
    return f"predictions file={path.name} unique={len(rows)} counts={counts}"


def latest_queue_log_dir() -> Path | None:
    paths = [path for path in (RUNS / "queue_logs").glob("qwen36_officialdocker_*") if path.is_dir()]
    paths.sort(key=lambda path: (path / "progress.log").stat().st_mtime if (path / "progress.log").exists() else path.stat().st_mtime)
    return paths[-1] if paths else None


def summarize_queue_progress(processes: str) -> tuple[str, str | None]:
    queue_dir = latest_queue_log_dir()
    if queue_dir is None:
        return "queue_progress=missing", None
    progress = queue_dir / "progress.log"
    if not progress.exists():
        return f"queue_progress dir={queue_dir.name} progress=missing", None

    lines = [line.strip() for line in progress.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    starts: list[str] = []
    closed: set[str] = set()
    done = failed = skipped = 0
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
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
    worker_alive = any(
        needle in processes
        for needle in (
            "run_qwen36_officialdocker_queue.sh",
            "run_generation_instance.py",
            "openhands.core.main",
            "prebuild_openhands_runtime_images.py",
        )
    )
    last_line = lines[-1] if lines else "empty"
    summary = (
        f"queue_progress dir={queue_dir.name} starts={len(starts)} "
        f"done={done} failed={failed} skipped={skipped} last='{last_line}'"
    )
    if open_case and not worker_alive:
        summary += f"\nANOMALY: open_case_without_worker case={open_case}"
    return summary, open_case


def inspect_case(instance_id: str) -> str:
    parts = [f"case={instance_id}"]
    runtime_log = RUNTIME_LOG_DIR / f"{instance_id}.log"
    if runtime_log.exists():
        excerpt = sh(
            [
                "bash",
                "-lc",
                f"rg -n 'ERROR|failed|curl|SSL|timeout|No such|not found|Traceback' {runtime_log} | tail -n 12 || true",
            ],
            timeout=10,
        )
        parts.append(f"runtime_log={runtime_log}")
        parts.append(excerpt if excerpt else "runtime_log_no_error_keywords")

    gen_dir = RUNS / "generation_logs" / instance_id
    gen_logs = sorted(gen_dir.glob("openhands_*.log")) if gen_dir.exists() else []
    if gen_logs:
        gen_log = gen_logs[-1]
        excerpt = sh(
            [
                "bash",
                "-lc",
                f"rg -n 'ERROR|failed|Traceback|Runtime|exit status|Max iterations|LLM' {gen_log} | tail -n 12 || true",
            ],
            timeout=10,
        )
        parts.append(f"generation_log={gen_log}")
        parts.append(excerpt if excerpt else "generation_log_no_error_keywords")
    return "\n".join(parts)


def one_check() -> str:
    manifest_summary, sample_cases = summarize_runtime_manifest()
    if sample_cases:
        samples = sample_cases
    else:
        samples = []
    random.shuffle(samples)
    processes = sh(["pgrep", "-af", "prebuild_openhands_runtime_images.py|run_qwen36_officialdocker_queue.sh|run_generation_instance.py|openhands.core.main|vllm serve"])
    queue_summary, open_case = summarize_queue_progress(processes)
    if open_case and open_case not in samples:
        samples.insert(0, open_case)

    sections = [
        f"===== monitor_at={datetime.now().isoformat()} =====",
        "processes:",
        processes,
        queue_summary,
        manifest_summary,
        summarize_predictions(),
        "latest_prebuild_log:",
        sh(["bash", "-lc", "ls -t openhands_swebench_lite/runs/runtime_images/prebuild_*.log 2>/dev/null | head -n 1 | xargs -r tail -n 12"], timeout=10),
    ]
    for iid in samples[:4]:
        sections.append("case_inspection:")
        sections.append(inspect_case(iid))
    return "\n".join(sections) + "\n"


def main() -> None:
    interval = int(os.environ.get("MONITOR_INTERVAL_SECONDS", "1800"))
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        with MONITOR_LOG.open("a", encoding="utf-8") as f:
            f.write(one_check())
            f.flush()
        time.sleep(interval)


if __name__ == "__main__":
    main()
