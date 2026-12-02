#!/usr/bin/env python3
"""Bound pathological terminal commands inside the Qwen3.5-4B L1 queue.

The Act Agent is allowed to run targeted repository commands, but a model can
occasionally request a 600-second command or recursively scan an entire data
mount.  During such a command vLLM has no request and its GPU appears idle.
This guard terminates only the offending terminal process group; it does not
terminate the L1 runner, delete an attempt, or alter a frozen localization.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import urllib.request


ROOT_MARKER = "/mica_new_verified_mini_matrix_20260920/qwen35_4b/"
RUNNER_MARKER = "run_ca_rewind_loop.py"
PORT_MARKER = "qwen35_l1_"
RUNTIME = Path("/var/tmp/jiayue_pu_mica_runtime/qwen35_4b_l1_tool_guard_20260921")
LOCK = RUNTIME / "guard.lock"
EVENTS = RUNTIME / "events.jsonl"
PID_FILE = RUNTIME / "guard.pid"


def proc_rows() -> dict[int, dict]:
    rows: dict[int, dict] = {}
    ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text()
            end = stat.rfind(")")
            fields = stat[end + 2 :].split()
            ppid = int(fields[1])
            pgid = int(fields[2])
            start_ticks = int(fields[19])
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            ).strip()
        except (OSError, ValueError, IndexError):
            continue
        rows[pid] = {
            "pid": pid,
            "ppid": ppid,
            "pgid": pgid,
            "age": max(0.0, uptime - start_ticks / ticks),
            "cmd": cmd,
        }
    return rows


def endpoint_idle(port: int) -> bool:
    try:
        text = urllib.request.urlopen(
            f"http://127.0.0.1:{port}/metrics", timeout=3
        ).read().decode(errors="replace")
    except Exception:
        return False
    total = 0.0
    for line in text.splitlines():
        if line.startswith("vllm:num_requests_running{") or line.startswith(
            "vllm:num_requests_waiting{"
        ):
            try:
                total += float(line.rsplit(None, 1)[-1])
            except ValueError:
                pass
    return total == 0.0


def log_event(payload: dict) -> None:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    payload = {"time": time.time(), **payload}
    with EVENTS.open("a") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def audit_once(*, dry_run: bool = False) -> int:
    rows = proc_rows()
    children: dict[int, list[int]] = {}
    for pid, row in rows.items():
        children.setdefault(row["ppid"], []).append(pid)
    roots = {
        pid: row
        for pid, row in rows.items()
        if RUNNER_MARKER in row["cmd"]
        and ROOT_MARKER in row["cmd"]
        and PORT_MARKER in row["cmd"]
    }
    killed = 0
    for root_pid, root in roots.items():
        port = None
        for candidate in range(8022, 8027):
            if f"qwen35_l1_{candidate}.yaml" in root["cmd"]:
                port = candidate
                break
        if port is None or not endpoint_idle(port):
            continue
        descendants: list[int] = []
        pending = list(children.get(root_pid, ()))
        while pending:
            pid = pending.pop()
            descendants.append(pid)
            pending.extend(children.get(pid, ()))
        for pid in descendants:
            row = rows.get(pid)
            if not row or row["pgid"] != pid:
                continue
            cmd = row["cmd"]
            broad_scan = (
                cmd.startswith("find /new_disk4 ")
                or cmd.startswith("find /new_disk1 ")
                or cmd.startswith("find / ")
            ) and "-maxdepth" not in cmd
            stale_tool = row["age"] >= 360 and any(
                token in cmd
                for token in ("sphinx-build", "pytest", "python -c", "python3 -c")
            )
            if not ((broad_scan and row["age"] >= 60) or stale_tool):
                continue
            event = {
                "runner_pid": root_pid,
                "port": port,
                "tool_pid": pid,
                "tool_pgid": row["pgid"],
                "age_seconds": round(row["age"], 1),
                "reason": "broad_mount_scan" if broad_scan else "idle_gpu_stale_tool",
                "command": cmd[:2000],
                "dry_run": dry_run,
            }
            log_event(event)
            if not dry_run:
                try:
                    os.killpg(row["pgid"], signal.SIGTERM)
                except ProcessLookupError:
                    continue
            killed += 1
    return killed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        PID_FILE.write_text(str(os.getpid()) + "\n")
        while True:
            audit_once(dry_run=args.dry_run)
            if args.once:
                return
            time.sleep(max(10, args.interval))


if __name__ == "__main__":
    main()
