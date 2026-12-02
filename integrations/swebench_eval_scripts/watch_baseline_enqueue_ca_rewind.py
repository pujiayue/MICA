#!/usr/bin/env python3
"""Watch baseline eval results and enqueue new unresolved cases to CA Rewind."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
MICA = ROOT / "mica_project"
EVAL_ROOT = ROOT / "openhands_swebench_lite/runs/official_qwen36_baseline_299_incremental_eval"
AUTO_TRAJ_DIR = MICA / "data/trajectories/official_qwen36_ca_rewind_auto_20260718"
AUTO_TASK_DIR = MICA / "data/evaluation/ca_rewind_auto_taskfiles"
AUTO_LOG_DIR = MICA / "logs"
REGISTRY = MICA / "data/evaluation/ca_rewind_auto_registry_20260718.json"
CONFIG = MICA / "experiments/final_3layer/config_ca_qwen_8010_official_unresolved.yaml"
SESSION_PREFIX = "mica_ca_rewind_qwen_official_unresolved_r5_auto"
EXP_TAG = "e63_qwen_official_unresolved_r5_auto"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def baseline_statuses() -> dict[str, str]:
    statuses: dict[str, str] = {}
    for path in EVAL_ROOT.glob("*/status.json"):
        data = read_json(path, {})
        iid = data.get("instance_id")
        status = data.get("status")
        if isinstance(iid, str) and isinstance(status, str):
            statuses[iid] = status
    return statuses


def ca_processed_ids() -> dict[str, dict[str, Any]]:
    processed: dict[str, dict[str, Any]] = {}
    for result_path in sorted((MICA / "data/evaluation").glob("ca_rewind_e63_qwen_official_unresolved_r5*/results.jsonl")):
        for line in result_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            task_id = row.get("task_id")
            if isinstance(task_id, str):
                processed[task_id] = {
                    "result_path": str(result_path),
                    "final_success": bool(row.get("final_success")),
                    "final_failure_reason": row.get("final_failure_reason"),
                    "error": row.get("error"),
                }
    return processed


def tmux_sessions() -> list[str]:
    proc = subprocess.run(["tmux", "ls"], text=True, capture_output=True)
    if proc.returncode != 0:
        return []
    return [line.split(":", 1)[0] for line in proc.stdout.splitlines() if line.strip()]


def active_ca_sessions() -> list[str]:
    return [s for s in tmux_sessions() if s.startswith(SESSION_PREFIX) or s.startswith("mica_ca_rewind_qwen_official_unresolved_r5_20260718")]


def launch_batch(ids: list[str]) -> dict[str, Any]:
    ts = stamp()
    task_file = AUTO_TASK_DIR / f"qwen36_unresolved_pending_{ts}.json"
    write_json(task_file, ids)

    export_cmd = [
        "python",
        str(ROOT / "openhands_swebench_lite/scripts/export_unresolved_official_history_to_mica_trajectories.py"),
        "--ids-file",
        str(task_file),
        "--task-file",
        str(task_file),
        "--out-dir",
        str(AUTO_TRAJ_DIR),
    ]
    subprocess.run(export_cmd, cwd=ROOT, check=True)

    session = f"{SESSION_PREFIX}_{ts}"
    log_path = AUTO_LOG_DIR / f"ca_rewind_qwen_official_unresolved_r5_auto_{ts}.log"
    cmd = (
        f"cd {MICA} && "
        "env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY "
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "MICA_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 "
        f"PYTHONPATH={MICA}:{MICA / 'scripts'} "
        "python scripts/run_ca_rewind_loop.py "
        f"--config {CONFIG.relative_to(MICA)} "
        f"--traj-dir {AUTO_TRAJ_DIR.relative_to(MICA)} "
        f"--task-file {task_file.relative_to(MICA)} "
        "--skills-dir experiments/final_3layer/data/skills "
        "--memory-dir experiments/final_3layer/data/memory/qwen_official_unresolved_r5_auto_20260718 "
        "--library data/skills/library.json "
        "--locator direct_llm_v2 "
        "--max-rounds 5 "
        "--swebench-only "
        f"--exp-tag {EXP_TAG} "
        f"> {log_path} 2>&1"
    )
    subprocess.run(["tmux", "new-session", "-d", "-s", session, cmd], check=True)
    return {"session": session, "task_file": str(task_file), "log_path": str(log_path), "ids": ids, "started_at": now()}


def load_registry() -> dict[str, Any]:
    data = read_json(REGISTRY, {})
    if not isinstance(data, dict):
        data = {}
    data.setdefault("batches", [])
    return data


def save_registry(data: dict[str, Any]) -> None:
    write_json(REGISTRY, data)


def tick(launch: bool) -> str:
    statuses = baseline_statuses()
    counts: dict[str, int] = {}
    for status in statuses.values():
        counts[status] = counts.get(status, 0) + 1

    unresolved = sorted(iid for iid, status in statuses.items() if status == "unresolved")
    processed = ca_processed_ids()
    active = active_ca_sessions()
    pending = [iid for iid in unresolved if iid not in processed]

    registry = load_registry()
    action = "none"
    if launch and pending and not active:
        batch = launch_batch(pending)
        registry["batches"].append(batch)
        save_registry(registry)
        action = f"launched {batch['session']} ids={pending}"
    elif pending and active:
        action = f"pending_wait_active ids={pending} active={active}"
    elif pending:
        action = f"pending_no_launch ids={pending}"

    ca_success = sum(1 for row in processed.values() if row.get("final_success"))
    line = (
        f"[{now()}] baseline_statuses={counts} unresolved={len(unresolved)} "
        f"ca_processed={len(processed)} ca_success={ca_success} "
        f"active_ca={active} pending={pending} action={action}"
    )
    return line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args()

    while True:
        try:
            print(tick(launch=not args.no_launch), flush=True)
        except Exception as exc:
            print(f"[{now()}] watcher_error={exc}", flush=True)
        if args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
