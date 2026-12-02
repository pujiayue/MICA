"""
批量收集 SWE-Master（SWE-Gym / R2E-Gym / SWE-rebench）训练集轨迹。

使用方法：
    # 默认：SWE-Gym 子集，收集 100 条
    uv run python scripts/collect_swemaster_trajectories.py

    # 指定数据源和数量
    uv run python scripts/collect_swemaster_trajectories.py --source swe_gym --limit 100
    uv run python scripts/collect_swemaster_trajectories.py --source r2e_gym --limit 50

    # 断点续跑
    uv run python scripts/collect_swemaster_trajectories.py --start 50

输出：
    data/trajectories/swemaster/{task_id}_{traj_id[:8]}.jsonl
    data/trajectories/swemaster/collection_summary_{source}_{timestamp}.json
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
# editable .pth missing for openhands-sdk; add paths manually
_SDK_ROOT = PROJECT_ROOT.parent / "agent_safety" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HOST_REPO_CACHE = "/tmp/swebench_repos"

VALID_SOURCES = ["swe_gym", "r2e_gym", "swe_rebench", "swe_smith"]


# ── Workspace preparation（与 collect_trajectories.py 相同逻辑）─────────────

def _clear_git_locks(repo_path: Path) -> None:
    for lock_file in repo_path.glob(".git/*.lock"):
        try:
            lock_file.unlink()
        except OSError:
            pass


def prepare_workspace(task) -> str:
    metadata = task.metadata or {}
    repo = metadata.get("repo", "")
    base_commit = metadata.get("base_commit", "")

    if not repo or not base_commit:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="mica_swemaster_")
        print(f"  [warn] No repo/base_commit; using temp dir {tmp}")
        return tmp

    repo_name = repo.split("/")[-1]
    base_repo = Path(HOST_REPO_CACHE) / repo_name
    worktree_path = Path(HOST_REPO_CACHE) / f"{repo_name}_{base_commit[:8]}"
    env = os.environ.copy()

    if not base_repo.exists():
        print(f"  Cloning {repo} ...")
        subprocess.run(
            ["git", "clone", "--filter=blob:none", f"https://github.com/{repo}.git", str(base_repo)],
            check=True, env=env, capture_output=True, timeout=600,
        )

    if worktree_path.exists():
        print(f"  Worktree cached: {worktree_path}")
        return str(worktree_path)

    already = subprocess.run(
        ["git", "-C", str(base_repo), "cat-file", "-t", base_commit],
        capture_output=True, text=True, env=env,
    ).stdout.strip()

    if already != "commit":
        fetch_env = env.copy()
        fetch_env["GIT_TERMINAL_PROMPT"] = "0"
        try:
            subprocess.run(
                ["git", "-C", str(base_repo), "fetch", "--depth=1", "origin", base_commit],
                env=fetch_env, capture_output=True, timeout=60, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            _clear_git_locks(base_repo)
            try:
                subprocess.run(
                    ["git", "-C", str(base_repo), "fetch", "--depth=100", "origin"],
                    env=fetch_env, capture_output=True, timeout=180, check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                _clear_git_locks(base_repo)
                raise RuntimeError(f"git fetch failed for {repo}: {e}") from e

            still_missing = subprocess.run(
                ["git", "-C", str(base_repo), "cat-file", "-t", base_commit],
                capture_output=True, text=True, env=env,
            ).stdout.strip()
            if still_missing != "commit":
                subprocess.run(
                    ["git", "-C", str(base_repo), "fetch", "--unshallow", "origin"],
                    env=fetch_env, capture_output=True, timeout=600, check=True,
                )

    try:
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add", "--detach", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=60,
        )
    except subprocess.CalledProcessError:
        subprocess.run(["git", "-C", str(base_repo), "worktree", "prune"], env=env, capture_output=True, timeout=30)
        import shutil
        if worktree_path.exists():
            shutil.rmtree(worktree_path, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add", "--detach", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=60,
        )

    commit_line = subprocess.run(
        ["git", "-C", str(worktree_path), "log", "--oneline", "-1"],
        capture_output=True, text=True, env=env,
    ).stdout.strip()
    print(f"  Worktree ready: {worktree_path} @ {commit_line}")
    return str(worktree_path)


# ── Task prompt builder ───────────────────────────────────────────────────────

def _parse_test_list(raw) -> list[str]:
    """Parse fail_to_pass which may be a str repr of a list or already a list."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [raw] if raw.strip() else []
    return []


def build_task_prompt(task) -> str:
    metadata = task.metadata or {}
    repo = metadata.get("repo", "")
    problem = task.description  # SWE-Master stores problem_statement in description
    fail_to_pass = _parse_test_list(metadata.get("fail_to_pass", []))
    fail_tests_str = "\n".join(f"  - {t}" for t in fail_to_pass) or "  (not specified)"

    return f"""TASK: Fix a bug in the `{repo}` codebase.

The repository is available in your current working directory.

## Problem
{problem}

## Failing Tests (must pass after your fix)
{fail_tests_str}

## Workflow
1. Explore the repository to understand the relevant code (use `find`, `grep`, `cat`)
2. Identify the exact files and lines that need to change
3. Apply the minimal necessary fix
4. Run the failing tests to verify your fix works
5. Do not modify test files
"""


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return {
        "model": cfg["llm"]["act_agent"]["model"],
        "base_url": cfg["llm"]["act_agent"]["base_url"],
        "api_key": cfg["llm"]["act_agent"]["api_key"],
        "max_tokens": cfg["llm"]["act_agent"].get("max_tokens", 4096),
        "log_dir": cfg["logging"]["phases"]["act_agent"],
    }


def already_collected(task_id: str, out_dir: Path) -> bool:
    return any(out_dir.glob(f"{task_id}_*.jsonl"))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="批量收集 SWE-Master 训练集轨迹")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source", default="swe_gym", choices=VALID_SOURCES,
                        help="SWE-Master 子集（默认 swe_gym）")
    parser.add_argument("--start", type=int, default=0, help="从第 N 个任务开始")
    parser.add_argument("--limit", type=int, default=100, help="最多处理 N 个任务（默认 100）")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[错误] 配置文件不存在：{config_path}")
        sys.exit(1)

    agent_config = load_config(str(config_path))
    data_dir = Path(args.data_dir)
    out_dir = data_dir / "trajectories" / "swemaster"
    out_dir.mkdir(parents=True, exist_ok=True)

    from mica.benchmark.swemaster_interface import SWEMasterInterface
    from mica.act_agent.act_agent import ActAgent

    print(f"[信息] 加载 SWE-Master 数据源：{args.source}")
    bench = SWEMasterInterface(sources=[args.source], data_dir=str(data_dir))
    all_tasks = bench.get_train_tasks() + bench.get_test_tasks()  # 用全量（无需限制 split）

    tasks_to_run = all_tasks[args.start:]
    if args.limit is not None:
        tasks_to_run = tasks_to_run[: args.limit]

    print(f"[信息] 数据源总任务：{len(all_tasks)}")
    print(f"[信息] 本次计划处理：{len(tasks_to_run)}（start={args.start}, limit={args.limit}）")
    print(f"[信息] 轨迹保存目录：{out_dir}")
    print(f"[信息] 使用模型：{agent_config['model']}")
    print()

    agent = ActAgent(config=agent_config, trajectory_dir=str(data_dir / "trajectories"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "config": {"model": agent_config["model"], "tasks_planned": len(tasks_to_run)},
        "results": [],
        "stats": {"total": 0, "success": 0, "failed": 0, "skipped": 0, "error": 0},
    }

    for i, task in enumerate(tasks_to_run):
        global_idx = args.start + i + 1
        print(f"[{global_idx}/{len(all_tasks)}] {task.task_id}")

        if args.skip_existing and already_collected(task.task_id, out_dir):
            print(f"  → 已有轨迹，跳过")
            summary["stats"]["skipped"] += 1
            summary["results"].append({"task_id": task.task_id, "status": "skipped"})
            continue

        t_start = time.time()
        try:
            workspace_path = prepare_workspace(task)
            task_prompt = build_task_prompt(task)
            result = agent.run(
                task_id=task.task_id,
                task_description=task_prompt,
                benchmark="swemaster",
                workspace=workspace_path,
                split="train",
            )
            elapsed = time.time() - t_start
            status = "success" if result.success else "failed"
            summary["stats"][status] += 1
            summary["stats"]["total"] += 1
            summary["results"].append({
                "task_id": task.task_id,
                "trajectory_id": result.trajectory_id,
                "trajectory_path": result.trajectory_path,
                "status": status,
                "total_steps": result.total_steps,
                "elapsed_s": round(elapsed, 1),
                "error": result.error,
            })
            print(f"  → {status} | {result.total_steps} 步 | {elapsed:.0f}s")

        except Exception as e:
            elapsed = time.time() - t_start
            summary["stats"]["error"] += 1
            summary["stats"]["total"] += 1
            summary["results"].append({"task_id": task.task_id, "status": "error", "elapsed_s": round(elapsed, 1), "error": str(e)})
            print(f"  → [异常] {e}")

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary_path = out_dir / f"collection_summary_{args.source}_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    s = summary["stats"]
    print(f"\n=== 收集完成 ===")
    print(f"总计：{s['total']}  成功：{s['success']}  失败：{s['failed']}  跳过：{s['skipped']}  异常：{s['error']}")
    print(f"汇总保存：{summary_path}")


if __name__ == "__main__":
    main()
