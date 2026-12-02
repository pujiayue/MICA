"""
批量收集 Claw-Eval general split 轨迹。

轨迹格式与 SWE-Bench 完全对齐（TrajectoryRecorder JSONL），可直接送入
Error Location Loop 和后续训练 Pipeline。

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready

    # 全量收集（断点续跑）
    uv run python scripts/collect_claw_eval_trajectories.py --skip-existing

    # 调试：只跑前 5 个任务
    uv run python scripts/collect_claw_eval_trajectories.py --limit 5

    # 指定 vLLM 端口（GPU4+5 用 8002）
    uv run python scripts/collect_claw_eval_trajectories.py --port 8002

    # 干跑
    uv run python scripts/collect_claw_eval_trajectories.py --dry-run

输出：
    data/trajectories/claw_eval/{task_id}_{traj_id[:8]}.jsonl  — 每个任务一条
    data/trajectories/claw_eval/collection_summary.json         — 汇总统计

轨迹格式（与 SWE-Bench 完全相同）：
    {"record_type": "meta", "trajectory_id": "...", "task_id": "...", ...}
    {"record_type": "step",  "step_id": "...", "action_type": "...", ...}
    {"record_type": "finish", "success": bool, "total_steps": int}
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Clear SOCKS/HTTP proxies
for _pkey in (
    "ALL_PROXY", "all_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "SOCKS_PROXY", "socks_proxy",
):
    os.environ.pop(_pkey, None)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

FIXTURES_DIR = PROJECT_ROOT / "data" / "claw_eval_fixtures"
TASKS_CACHE = PROJECT_ROOT / "data" / "claw_eval_tasks_general.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "trajectories" / "claw_eval"


# ---------------------------------------------------------------------------
# Fixture setup
# ---------------------------------------------------------------------------


def setup_workspace_with_fixtures(task: dict, base_workspace: str) -> str:
    """Copy task fixture files into a temp workspace.

    Returns the workspace path (same as base_workspace, with fixtures added).
    """
    ws = Path(base_workspace)
    ws.mkdir(parents=True, exist_ok=True)

    fixture_paths = task.get("fixture", [])
    if not fixture_paths:
        return str(ws)

    fixtures_root = FIXTURES_DIR
    missing = []

    for rel_path in fixture_paths:
        # rel_path is like "fixtures/gmail/inbox.json"
        # In fixtures.tar.gz, it might be at different nesting levels
        src = fixtures_root / rel_path
        if not src.exists():
            # Try without "fixtures/" prefix
            alt_rel = rel_path.replace("fixtures/", "", 1)
            src = fixtures_root / alt_rel
        if not src.exists():
            # Try directly inside fixtures/
            src = fixtures_root / "fixtures" / Path(rel_path).name
        if not src.exists():
            missing.append(rel_path)
            continue

        dest = ws / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    if missing:
        # Write placeholder files so the agent can at least see the paths
        for rel_path in missing:
            placeholder = ws / rel_path
            placeholder.parent.mkdir(parents=True, exist_ok=True)
            placeholder.write_text(
                json.dumps({"note": "fixture data not available", "path": rel_path}, ensure_ascii=False)
            )

    return str(ws)


def build_task_prompt(task: dict) -> str:
    """Build a comprehensive agent prompt from a Claw-Eval task."""
    task_id = task["task_id"]
    query = task["query"]
    category = task.get("category", "general")
    language = task.get("language", "en")
    fixture_paths = task.get("fixture", [])

    fixture_desc = ""
    if fixture_paths:
        paths_str = "\n".join(f"  - {p}" for p in fixture_paths)
        fixture_desc = f"""
## Available Data Files

The following fixture files have been placed in your working directory:
{paths_str}

Read these files to understand the data, then complete the task.
"""

    lang_hint = ""
    if language == "zh":
        lang_hint = "\n(Please respond in Chinese / 请用中文回答)\n"

    prompt = f"""TASK: {task_id}  [Category: {category}]
{lang_hint}
## Instructions

{query}
{fixture_desc}
## Completion Requirements

1. Read the provided data files (if any)
2. Complete the task described above
3. Output your final answer or results clearly
4. Indicate when the task is complete with a summary of what you accomplished

Use terminal commands (cat, python3, jq, etc.) to read and process the data files as needed.
"""
    return prompt.strip()


# ---------------------------------------------------------------------------
# Trajectory collection
# ---------------------------------------------------------------------------


def get_existing_task_ids(output_dir: Path) -> set[str]:
    """Return task_ids already collected."""
    ids: set[str] = set()
    for p in output_dir.rglob("*.jsonl"):
        try:
            with open(p, encoding="utf-8") as f:
                first = json.loads(f.readline())
            task_id = first.get("task_id", "")
            if task_id:
                ids.add(task_id)
        except Exception:
            pass
    return ids


def run_one_task(task: dict, act_cfg: dict, output_dir: Path) -> dict:
    """Run Act Agent on one Claw-Eval task.

    Returns a summary dict aligned with SWE-Bench collection output.
    """
    from mica.act_agent.act_agent import ActAgent

    task_id = task["task_id"]
    workspace = tempfile.mkdtemp(prefix=f"claw_{task_id[:20]}_")

    try:
        # Set up fixture files in workspace
        setup_workspace_with_fixtures(task, workspace)
        prompt = build_task_prompt(task)

        agent = ActAgent(config=act_cfg, trajectory_dir=str(output_dir))
        result = agent.run(
            task_id=task_id,
            task_description=prompt,
            workspace=workspace,
            benchmark="claw_eval",
            split="general",
        )
        return {
            "task_id": task_id,
            "trajectory_id": result.trajectory_id,
            "trajectory_path": result.trajectory_path,
            "success": result.success,
            "total_steps": result.total_steps,
            "error": result.error or "",
            "category": task.get("category", ""),
            "language": task.get("language", ""),
        }
    except Exception as exc:
        return {
            "task_id": task_id,
            "trajectory_id": "",
            "trajectory_path": "",
            "success": False,
            "total_steps": 0,
            "error": str(exc),
            "category": task.get("category", ""),
            "language": task.get("language", ""),
        }
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run(args):
    # Load tasks from local JSON cache (downloaded from HuggingFace parquet)
    if not TASKS_CACHE.exists():
        print(f"ERROR: Task cache not found at {TASKS_CACHE}")
        print("Run: uv run python scripts/download_claw_eval_tasks.py")
        sys.exit(1)

    tasks = json.loads(TASKS_CACHE.read_text(encoding="utf-8"))
    print(f"Loaded {len(tasks)} Claw-Eval general tasks")

    # Check fixture availability
    n_fixtures_ready = 0
    for t in tasks[:5]:
        for fx in t.get("fixture", []):
            src = FIXTURES_DIR / fx
            alt = FIXTURES_DIR / fx.replace("fixtures/", "", 1)
            if src.exists() or alt.exists():
                n_fixtures_ready += 1
    if n_fixtures_ready == 0:
        print(
            f"WARNING: Fixture files not found in {FIXTURES_DIR}. "
            "Placeholder files will be used (lower quality trajectories). "
            "Check logs/claw_eval_fixtures_download.log for download progress."
        )
    else:
        print(f"Fixtures available: {n_fixtures_ready}/5 spot-check passed")

    # Build act agent config (pointing to GPU4+5 vLLM on port 8002)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    act_cfg = dict(cfg["llm"]["act_agent"])
    if args.port:
        act_cfg["base_url"] = f"http://localhost:{args.port}/v1"
        print(f"Using vLLM at port {args.port}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Skip existing
    existing_ids: set[str] = set()
    if args.skip_existing:
        existing_ids = get_existing_task_ids(OUTPUT_DIR)
        print(f"Skipping {len(existing_ids)} already-collected tasks")

    to_run = [t for t in tasks if t["task_id"] not in existing_ids]
    if args.start:
        to_run = to_run[args.start:]
    if args.limit:
        to_run = to_run[:args.limit]

    # Optional filter by category
    if args.category:
        to_run = [t for t in to_run if t.get("category") == args.category]

    print(f"Will run {len(to_run)} tasks (workers=1, sequential)")

    if args.dry_run:
        for t in to_run:
            print(f"  [dry-run] {t['task_id']}  [{t['category']}]  {t['query'][:60]}")
        return

    if not to_run:
        print("Nothing to process.")
        return

    # Collect
    results = []
    success_n = 0
    t_start = time.time()

    for i, task in enumerate(to_run, 1):
        label = f"[{i}/{len(to_run)}] {task['task_id']}"
        print(f"{label} [{task['category']}] ...", end=" ", flush=True)
        t0 = time.time()

        summary = run_one_task(task, act_cfg, OUTPUT_DIR)
        elapsed = round(time.time() - t0, 1)
        summary["elapsed"] = elapsed
        results.append(summary)

        if summary["success"]:
            success_n += 1
            status = "✓"
        elif summary["error"]:
            status = f"✗ ERR: {summary['error'][:60]}"
        else:
            status = "✗ failed"

        print(f"{status}  ({elapsed}s)")

    # Save summary (aligned with SWE-Bench collection_summary.json format)
    total_elapsed = round(time.time() - t_start)
    summary_data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "claw_eval",
        "split": "general",
        "vllm_port": args.port or cfg["llm"]["act_agent"]["base_url"],
        "total_tasks": len(to_run),
        "success": success_n,
        "failed": len(to_run) - success_n,
        "total_elapsed_s": total_elapsed,
        "results": results,
    }
    summary_path = OUTPUT_DIR / "collection_summary.json"
    summary_path.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False))

    print(f"\nDone — {success_n}/{len(to_run)} success")
    print(f"Output dir  → {OUTPUT_DIR}")
    print(f"Summary     → {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Collect Claw-Eval general split trajectories (SWE-Bench format)"
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="vLLM server port override (default: use config.yaml base_url, i.e. 8000)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run at most N tasks (debug)",
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="Skip first N tasks (resume by index)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip already-collected tasks (by task_id in output dir)",
    )
    parser.add_argument(
        "--category", default=None,
        help="Only run tasks of this category (e.g. workflow, ops, finance)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print tasks without running",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to MICA config.yaml",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
