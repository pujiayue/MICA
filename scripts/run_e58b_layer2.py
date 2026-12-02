"""
run_e58b_layer2.py — Layer 2 step-level checklist 实验（E58b）

实现方式：
  将 MANDATORY CHECKLIST 通过 ActAgent.run(ca_feedback=...) 注入，
  此参数会被 prepend 到系统提示最前面（最高优先级），
  告知 agent 在每步 action 前必须逐项检查。

对比 E58a（Layer 3）：
  E58a: MI skills → "Here are relevant skills, apply where appropriate"（引导式）
  E58b: MI skills → "MANDATORY CHECKLIST: check before EVERY action"（强制式）

Usage:
  uv run python scripts/run_e58b_layer2.py --limit 100
  uv run python scripts/run_e58b_layer2.py --limit 5 --dry-run  # 预览注入格式
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_SDK_ROOT = PROJECT_ROOT.parent / "agent_safety" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_write_lock = threading.Lock()
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: Mandatory per-step checklist (derived from E57a MI analysis)
# ─────────────────────────────────────────────────────────────────────────────

LAYER2_CHECKLIST = """\
╔══════════════════════════════════════════════════════════════════════╗
║        MANDATORY PRE-ACTION CHECKLIST — CHECK BEFORE EVERY ACTION  ║
║   These patterns caused the most failures in software agent tasks.  ║
╚══════════════════════════════════════════════════════════════════════╝

Before you generate EACH AND EVERY action, explicitly verify:

[1] ASSIGN RETURN VALUES:
    If calling str.replace(), bytes.replace(), strip(), encode(), etc. →
    MUST assign: `result = x.method(...)`, NOT just `x.method(...)`.
    Python strings/bytes are immutable — unassigned calls have zero effect.

[2] READ BEFORE MODIFYING CODE:
    If about to edit a function or class →
    MUST cat/view the COMPLETE current implementation first.
    Never rewrite code you haven't fully read.

[3] VERIFY FILE LOCATION VIA GREP:
    If about to edit a file based on error message keywords →
    MUST run `grep -r '<class_or_func>' . -l` to confirm it's the right file.
    Error messages point to symptoms, not always to fix locations.

[4] VERIFY PATHS EXIST BEFORE WRITING:
    If about to write to any absolute path (especially /tmp/) →
    MUST run `ls <parent_dir>` first. Run `mkdir -p <parent_dir>` if missing.

[5] STOP REPEATING FAILED ACTIONS:
    If the current observation shows the same error as the previous step →
    MUST diagnose the root blocker first. Never repeat a failed action.

[6] EXECUTE YOUR ANALYSIS CONCLUSION:
    If your reasoning identified 'fix is in <file>.<method>' →
    MUST edit THAT file NOW. Do not defer. Act on your analysis immediately.

[7] FIX CODE, NOT ENVIRONMENT:
    If task is a code bug fix and you're about to debug environment →
    RECONSIDER. Implement the source code fix directly.
    Exception: `pip install -e .` if ModuleNotFoundError blocks file reading.

[8] COMPLETE IMPLEMENTATION IN ONE STEP:
    If writing a solution or replacing a function →
    MUST write the COMPLETE implementation. No truncation, no stubs.

──────────────────────────────────────────────────────────────────────────
This checklist is MANDATORY. Skipping it is the primary cause of failure.
After checking all 8 items, proceed with your action.
──────────────────────────────────────────────────────────────────────────

"""


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def write_record(out_file: Path, record: dict) -> None:
    with _write_lock:
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_task(task, benchmark_name: str, agent, out_dir: Path) -> dict:
    """Run one task with Layer 2 checklist injection."""
    from mica.benchmark.swebench_interface import SWEBenchTask
    task_id = task.task_id if hasattr(task, "task_id") else task["task_id"]
    description = task.description if hasattr(task, "description") else task.get("description", "")

    meta = {}
    if hasattr(task, "metadata") and task.metadata:
        meta = task.metadata
    elif isinstance(task, dict):
        meta = task.get("metadata", {})

    fail_to_pass = meta.get("fail_to_pass", []) if meta else []
    test_patch = meta.get("test_patch", "") if meta else ""
    pass_to_pass = meta.get("pass_to_pass", []) if meta else []

    t0 = time.time()
    try:
        result = agent.run(
            task_id=task_id,
            task_description=description,
            benchmark=benchmark_name,
            ca_feedback=LAYER2_CHECKLIST,   # ← Layer 2 checklist injected here
            task_fail_to_pass=fail_to_pass or None,
            task_test_patch=test_patch or None,
            task_pass_to_pass=pass_to_pass or None,
        )
        elapsed = round(time.time() - t0, 1)
        return {
            "task_id": task_id,
            "benchmark": benchmark_name,
            "layer": 2,
            "success": result.success,
            "total_steps": result.total_steps,
            "checklist_injected": True,
            "checklist_chars": len(LAYER2_CHECKLIST),
            "elapsed_s": elapsed,
        }
    except Exception as exc:
        return {
            "task_id": task_id,
            "benchmark": benchmark_name,
            "layer": 2,
            "success": False,
            "error": str(exc)[:300],
            "elapsed_s": round(time.time() - t0, 1),
        }


def main():
    parser = argparse.ArgumentParser(description="E58b Layer 2 step-level checklist experiment")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Print checklist and exit")
    args = parser.parse_args()

    if args.dry_run:
        print(f"Layer 2 Checklist ({len(LAYER2_CHECKLIST)} chars):\n")
        print(LAYER2_CHECKLIST)
        print(f"[DRY RUN] Would inject above into ca_feedback for every task.")
        return

    config = load_config(args.config)

    # Disable skill retriever — Layer 2 uses only the checklist injection
    config.setdefault("skills_evolution", {})["enabled"] = False

    # Output setup
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "data/evaluation" / f"e58b_layer2_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"

    # Save experiment config
    exp_cfg = {
        "experiment": "e58b_layer2",
        "layer": 2,
        "limit": args.limit,
        "workers": args.workers,
        "checklist_chars": len(LAYER2_CHECKLIST),
        "skills_disabled": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(exp_cfg, f, indent=2)

    print(f"E58b Layer 2 | output: {out_dir}")
    print(f"Checklist: {len(LAYER2_CHECKLIST)} chars injected as ca_feedback")

    # Load tasks
    from mica.benchmark.swebench_interface import SWEBenchLite
    data_dir = config.get("benchmark", {}).get("data_dir", "data/trajectories")
    splits_file = config.get("benchmark", {}).get("splits_file", "data/splits.json")
    bench = SWEBenchLite(data_dir=data_dir, splits_file=splits_file)
    all_tasks = list(bench.get_test_tasks())
    tasks = all_tasks[args.start: args.start + args.limit]
    print(f"Tasks: {len(tasks)}")

    # Init agent (skills disabled)
    from mica.act_agent.act_agent import ActAgent
    agent = ActAgent(config=config, trajectory_dir=str(out_dir / "trajectories"))

    # Run in parallel
    results = []
    n_success = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_task, task, "swebench_lite", agent, out_dir): task
            for task in tasks
        }
        done = 0
        for future in as_completed(futures):
            done += 1
            try:
                record = future.result()
            except Exception as exc:
                task = futures[future]
                tid = task.task_id if hasattr(task, "task_id") else "?"
                record = {"task_id": tid, "layer": 2, "success": False, "error": str(exc)[:200]}
            results.append(record)
            write_record(results_file, record)
            if record.get("success"):
                n_success += 1
            elapsed = time.time() - t_start
            print(
                f"[{done}/{len(tasks)}] {record['task_id']} "
                f"{'✅' if record.get('success') else '❌'} "
                f"| {n_success}/{done} ({100*n_success/max(done,1):.1f}%) "
                f"| {elapsed/60:.1f}min"
            )

    # Summary
    total = len(results)
    success = sum(1 for r in results if r.get("success"))
    elapsed_total = time.time() - t_start
    summary = {
        "experiment": "e58b_layer2",
        "layer": 2,
        "n_total": total,
        "n_success": success,
        "success_rate": round(success / max(total, 1), 4),
        "elapsed_total_s": round(elapsed_total, 1),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*50}")
    print(f"E58b Layer 2 Results")
    print(f"  Success: {success}/{total} = {100*success/max(total,1):.1f}%")
    print(f"  Checklist chars: {len(LAYER2_CHECKLIST)}")
    print(f"  Time: {elapsed_total/3600:.1f}h")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()
