"""
collect_swebench_missing100.py — 收集 SWE-bench-lite 缺失的 100 个 MICA-test 任务基线轨迹

目标：对 SWE-bench-lite 测试集中缺少基线轨迹的 100 个任务运行 Act Agent，
      将轨迹写入 data/trajectories/train/，供 Phase B L1 CA rewind 使用。

任务列表：data/phase_b_missing_100_tasks.json（100 个 task_id）

用法：
  uv run python scripts/collect_swebench_missing100.py
  uv run python scripts/collect_swebench_missing100.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
os.environ.setdefault("MICA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

HOST_REPO_CACHE = "/tmp/swebench_repos_missing100"
TRAJ_DIR = PROJECT_ROOT / "data" / "trajectories"
TASK_FILE = PROJECT_ROOT / "data" / "phase_b_missing_100_tasks.json"
OUT_RESULTS = PROJECT_ROOT / "data" / "evaluation" / "phase_b_baseline_missing100.jsonl"

_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_write_lock = threading.Lock()


def _load_config() -> dict:
    import yaml
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _prepare_workspace(task_id: str, base_commit: str, repo_url: str) -> str:
    import re
    repo_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", task_id)
    worktree_base = Path(HOST_REPO_CACHE) / f"task_{repo_slug}"
    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    cache_repo = Path(HOST_REPO_CACHE) / repo_name

    with _clone_locks[repo_name]:
        if not cache_repo.exists():
            subprocess.run(
                ["git", "clone", "--quiet", repo_url, str(cache_repo)],
                check=True, capture_output=True,
            )

    if worktree_base.exists():
        subprocess.run(["rm", "-rf", str(worktree_base)], check=True)

    subprocess.run(
        ["git", "-C", str(cache_repo), "worktree", "add",
         "--detach", str(worktree_base), base_commit],
        check=True, capture_output=True,
    )
    return str(worktree_base)


def _cleanup_workspace(workspace: str) -> None:
    try:
        subprocess.run(["rm", "-rf", workspace], capture_output=True)
    except Exception:
        pass


def run_one_task(task: dict, cfg: dict, dry_run: bool = False) -> dict:
    from mica.act_agent.act_agent import ActAgent

    task_id = task["instance_id"]
    task_desc = task.get("problem_statement", "")[:1500]
    base_commit = task.get("base_commit", "")
    repo = task.get("repo", "")
    repo_url = f"https://github.com/{repo}" if not repo.startswith("http") else repo

    fail_to_pass = task.get("FAIL_TO_PASS") or []
    pass_to_pass = task.get("PASS_TO_PASS") or []
    test_patch = task.get("test_patch") or ""

    t0 = time.time()
    workspace = None
    try:
        workspace = _prepare_workspace(task_id, base_commit, repo_url)
    except Exception as e:
        return {"task_id": task_id, "success": False,
                "error": f"workspace_setup_failed: {e}", "elapsed_s": time.time() - t0}

    if dry_run:
        _cleanup_workspace(workspace or "")
        return {"task_id": task_id, "success": False, "error": "dry_run", "elapsed_s": 0.1}

    agent_cfg = cfg.get("llm", {}).get("act_agent", {})
    try:
        agent = ActAgent(config=agent_cfg, trajectory_dir=str(TRAJ_DIR))
        result = agent.run(
            task_id=task_id,
            task_description=task_desc,
            workspace=workspace,
            benchmark="swebench_lite",
            split="train",
            task_fail_to_pass=fail_to_pass if fail_to_pass else None,
            task_test_patch=test_patch if test_patch else None,
            task_pass_to_pass=pass_to_pass if pass_to_pass else None,
        )
        success = result.success
        traj_path = result.trajectory_path
        error = result.error
    except Exception as e:
        success = False
        traj_path = ""
        error = str(e)

    _cleanup_workspace(workspace or "")

    rec = {
        "task_id": task_id,
        "success": success,
        "elapsed_s": round(time.time() - t0, 1),
        "traj_path": str(traj_path),
        "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _write_lock:
        with open(OUT_RESULTS, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def main():
    parser = argparse.ArgumentParser(description="Collect baseline trajectories for 100 missing MICA-test tasks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = _load_config()
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.touch()

    if not TASK_FILE.exists():
        print(f"[ERROR] Task file not found: {TASK_FILE}")
        sys.exit(1)

    with open(TASK_FILE) as f:
        missing_task_ids = set(json.load(f))
    print(f"[INFO] Loaded {len(missing_task_ids)} missing task IDs")

    # Load SWE-bench-lite dataset
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    tasks = [t for t in ds if t["instance_id"] in missing_task_ids]
    print(f"[INFO] Found {len(tasks)} tasks in dataset")

    # Skip already completed
    completed = set()
    if OUT_RESULTS.exists():
        for line in OUT_RESULTS.read_text().splitlines():
            try:
                completed.add(json.loads(line)["task_id"])
            except Exception:
                pass
    tasks = [t for t in tasks if t["instance_id"] not in completed]
    print(f"[INFO] {len(tasks)} tasks to run ({len(completed)} already completed)")

    Path(HOST_REPO_CACHE).mkdir(parents=True, exist_ok=True)

    successes = 0
    for i, task in enumerate(tasks, 1):
        rec = run_one_task(task, cfg, dry_run=args.dry_run)
        if rec.get("success"):
            successes += 1
        rate = successes / i * 100
        print(f"  [{i}/{len(tasks)}] {task['instance_id']}: "
              f"{'✅' if rec.get('success') else '❌'}  running={rate:.1f}%  elapsed={rec.get('elapsed_s', 0):.0f}s")

    total = i if tasks else 0
    print(f"\n{'='*60}")
    print(f"完成: {successes}/{total} = {successes/max(total,1)*100:.1f}%")
    print(f"轨迹已写入: {TRAJ_DIR}/train/")


if __name__ == "__main__":
    main()
