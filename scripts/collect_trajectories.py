"""
批量收集 SWE-Bench-Lite 训练集轨迹。

使用方法：
    # 前提：vLLM 推理服务已启动（见 config.yaml → llm.act_agent.base_url）
    cd /new_disk1/jiayue_pu_data/code_ready
    uv run python scripts/collect_trajectories.py

    # 从第 N 个任务开始（断点续跑）
    uv run python scripts/collect_trajectories.py --start 50

    # 只跑前 10 个任务（调试用）
    uv run python scripts/collect_trajectories.py --limit 10

    # 使用非默认配置文件
    uv run python scripts/collect_trajectories.py --config /path/to/config.yaml

输出：
    data/trajectories/train/{task_id}_{traj_id[:8]}.jsonl   — 每个任务一个轨迹文件
    data/trajectories/collection_summary.json               — 本次收集的汇总统计
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mica.utils.telemetry import init_telemetry

# Remove SOCKS proxy (all_proxy) — httpx requires socksio which is not installed.
# Keep http_proxy / https_proxy so git clone can reach GitHub via HTTP proxy.
# Set no_proxy so vLLM (localhost:8000) is not sent through the proxy.
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"

HOST_REPO_CACHE = "/tmp/swebench_repos"


def prepare_workspace(task) -> str:
    """Prepare an isolated workspace for a task at the exact base_commit.

    Strategy:
    1. Maintain one bare/shared clone per repo under HOST_REPO_CACHE/{repo_name}.
    2. For each task, create a git worktree at HOST_REPO_CACHE/{repo_name}_{commit[:8]}
       so each task gets its own working directory without a full re-clone.
    3. If the worktree already exists, reuse it (idempotent).
    """
    metadata = task.metadata or {}
    repo = metadata.get("repo", "")
    base_commit = metadata.get("base_commit", "")

    if not repo or not base_commit:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="mica_workspace_")
        print(f"  [warn] No repo/base_commit in task metadata; using temp dir {tmp}")
        return tmp

    repo_name = repo.split("/")[-1]
    base_repo = Path(HOST_REPO_CACHE) / repo_name        # shared clone
    worktree_path = Path(HOST_REPO_CACHE) / f"{repo_name}_{base_commit[:8]}"
    env = os.environ.copy()

    # Step 1: ensure the shared clone exists (any depth — we'll fetch specific commits)
    if not base_repo.exists():
        print(f"  Cloning {repo} ...")
        subprocess.run(
            ["git", "clone", "--filter=blob:none",
             f"https://github.com/{repo}.git", str(base_repo)],
            check=True, env=env, capture_output=True, timeout=600,
        )

    # Step 2: reuse only a real git worktree at the requested commit. Older
    # Docker/host runs left unpacked repository directories at this path.
    if worktree_path.exists():
        head = subprocess.run(
            ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, env=env,
        ).stdout.strip()
        if head == base_commit:
            print(f"  Worktree cached: {worktree_path} @ {head}")
            return str(worktree_path)
        print(f"  Removing stale non-git/wrong-commit worktree: {worktree_path}")
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "prune"],
            env=env, capture_output=True, timeout=30,
        )
        shutil.rmtree(worktree_path, ignore_errors=True)

    # Step 3: ensure the target commit is locally available
    already = subprocess.run(
        ["git", "-C", str(base_repo), "cat-file", "-t", base_commit],
        capture_output=True, text=True, env=env,
    ).stdout.strip()
    if already != "commit":
        fetch_env = env.copy()
        fetch_env["GIT_TERMINAL_PROMPT"] = "0"
        fetch_env["GIT_SSH_COMMAND"] = "ssh -o ConnectTimeout=10"

        def _clear_git_locks(repo_path: Path) -> None:
            """Remove stale git lock files left by timed-out fetch processes."""
            for lock_file in repo_path.glob(".git/*.lock"):
                try:
                    lock_file.unlink()
                    print(f"  [info] removed stale lock: {lock_file.name}")
                except OSError:
                    pass

        # GitHub doesn't always allow fetching arbitrary commits by hash with --depth=1.
        # Fallback: fetch recent history so the commit becomes reachable locally.
        try:
            subprocess.run(
                ["git", "-C", str(base_repo), "fetch", "--depth=1", "origin", base_commit],
                env=fetch_env, capture_output=True, timeout=60, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            _clear_git_locks(base_repo)
            print(f"  [warn] shallow fetch by commit failed; fetching recent history...")
            try:
                subprocess.run(
                    ["git", "-C", str(base_repo), "fetch", "--depth=100", "origin"],
                    env=fetch_env, capture_output=True, timeout=180, check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                _clear_git_locks(base_repo)
                raise RuntimeError(
                    f"git fetch failed for {base_repo.name} (commit {base_commit[:8]}): {e}"
                ) from e
            # If still not found, unshallow the entire repo
            still_missing = subprocess.run(
                ["git", "-C", str(base_repo), "cat-file", "-t", base_commit],
                capture_output=True, text=True, env=env,
            ).stdout.strip()
            if still_missing != "commit":
                print(f"  [warn] commit still missing; unshallowing full repo...")
                try:
                    subprocess.run(
                        ["git", "-C", str(base_repo), "fetch", "--unshallow", "origin"],
                        env=fetch_env, capture_output=True, timeout=600, check=True,
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                    _clear_git_locks(base_repo)
                    raise RuntimeError(
                        f"git unshallow failed for {base_repo.name}: {e}"
                    ) from e

    # Step 4: create a worktree at the specific commit
    # If the worktree path already exists but is stale/broken, remove and recreate it.
    try:
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add",
             "--detach", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=60,
        )
    except subprocess.CalledProcessError:
        # Prune stale worktree registrations and retry once
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "prune"],
            env=env, capture_output=True, timeout=30,
        )
        if worktree_path.exists():
            shutil.rmtree(worktree_path, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add",
             "--detach", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=60,
        )
    commit_line = subprocess.run(
        ["git", "-C", str(worktree_path), "log", "--oneline", "-1"],
        capture_output=True, text=True, env=env,
    ).stdout.strip()
    print(f"  Worktree ready: {worktree_path} @ {commit_line}")
    return str(worktree_path)


def build_task_prompt(task) -> str:
    """Build a detailed prompt for the Act Agent from SWE-Bench task metadata."""
    metadata = task.metadata or {}
    repo = metadata.get("repo", "")
    problem = metadata.get("problem_statement", task.description)
    hints = metadata.get("hints_text", "")
    fail_to_pass = metadata.get("FAIL_TO_PASS", [])
    if isinstance(fail_to_pass, str):
        import json as _json
        try:
            fail_to_pass = _json.loads(fail_to_pass)
        except Exception:
            fail_to_pass = []

    fail_tests_str = "\n".join(f"  - {t}" for t in fail_to_pass) or "  (not specified)"

    prompt = f"""TASK: Fix a bug in the `{repo}` codebase.

The repository is available in your current working directory.

## Problem
{problem}
"""
    if hints:
        prompt += f"\n## Hints\n{hints}\n"

    prompt += f"""
## Failing Tests (must pass after your fix)
{fail_tests_str}

## Workflow
1. Explore the repository to understand the relevant code (use `find`, `grep`, `cat`)
2. Identify the exact files and lines that need to change
3. Apply the minimal necessary fix
4. Run the failing tests to verify your fix works
5. Do not modify test files
"""
    return prompt


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return {
        "model": cfg["llm"]["act_agent"]["model"],
        "base_url": cfg["llm"]["act_agent"]["base_url"],
        "api_key": cfg["llm"]["act_agent"]["api_key"],
        "max_tokens": cfg["llm"]["act_agent"].get("max_tokens", 4096),
        "log_dir": cfg["logging"]["phases"]["act_agent"],
        "observability": cfg.get("observability", {}),
    }


def already_collected(task_id: str, train_dir: Path) -> bool:
    """Only skip trajectories that contain a terminal recorder record.

    A file can exist after an API/workspace crash, so file existence alone is
    not a valid resume marker.
    """
    for path in train_dir.glob(f"{task_id}_*.jsonl"):
        try:
            with path.open() as f:
                records = [json.loads(line) for line in f if line.strip()]
            if any(record.get("record_type") in {"finish", "trajectory_end"}
                   for record in records):
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def main():
    parser = argparse.ArgumentParser(description="批量收集 SWE-Bench-Lite 训练集轨迹")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--start", type=int, default=0, help="从第 N 个任务开始（用于断点续跑）")
    parser.add_argument("--limit", type=int, default=None, help="最多处理 N 个任务（调试用）")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="跳过已有轨迹的任务（默认开启）")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                        help="不跳过已有轨迹的任务")
    parser.add_argument("--data-dir", default="data", help="数据目录（默认 data/）")
    parser.add_argument("--output-root", default=None,
                        help="轨迹输出根目录；默认 data/trajectories。")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="覆盖 ActAgent 单次运行最大迭代数。")
    parser.add_argument("--base-url", default=None,
                        help="覆盖 ActAgent LLM OpenAI-compatible base URL。")
    parser.add_argument("--api-key", default=None,
                        help="覆盖 ActAgent LLM API key。")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="覆盖 ActAgent 单次 LLM 输出 token 上限。")
    args = parser.parse_args()

    # 加载配置
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[错误] 配置文件不存在：{config_path}")
        sys.exit(1)

    agent_config = load_config(str(config_path))
    if args.max_iterations is not None:
        agent_config["max_iteration_per_run"] = args.max_iterations
        agent_config["act_max_iterations"] = args.max_iterations
    if args.base_url is not None:
        agent_config["base_url"] = args.base_url
    if args.api_key is not None:
        agent_config["api_key"] = args.api_key
    if args.max_tokens is not None:
        agent_config["max_tokens"] = args.max_tokens
    obs = agent_config.pop("observability", {})
    if obs.get("enabled", True):
        init_telemetry(
            service_name=obs.get("service_name", "mica.collect"),
            otlp_endpoint=obs.get("otlp_endpoint", ""),
        )
    data_dir = args.data_dir
    trajectory_root = Path(args.output_root) if args.output_root else Path(data_dir) / "trajectories"
    train_dir = trajectory_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    # 加载划分
    splits_file = Path(data_dir) / "splits.json"
    if not splits_file.exists():
        print("[错误] data/splits.json 不存在，请先运行：")
        print("  uv run python scripts/generate_splits.py")
        sys.exit(1)

    from mica.benchmark.swebench_interface import SWEBenchLite
    from mica.act_agent.act_agent import ActAgent

    bench = SWEBenchLite(
        data_dir=data_dir,
        splits_file=str(splits_file),
    )
    train_tasks = bench.get_train_tasks()

    if not train_tasks:
        print("[错误] 未能加载训练任务。请检查 data/swebench_lite_tasks.json")
        sys.exit(1)

    # 应用 start/limit 参数
    tasks_to_run = train_tasks[args.start:]
    if args.limit is not None:
        tasks_to_run = tasks_to_run[: args.limit]

    print(f"[信息] 训练集总任务：{len(train_tasks)} 个")
    print(f"[信息] 本次计划处理：{len(tasks_to_run)} 个（start={args.start}）")
    print(f"[信息] 轨迹保存目录：{train_dir}")
    print(f"[信息] 使用模型：{agent_config['model']}")
    print()

    agent = ActAgent(config=agent_config, trajectory_dir=str(trajectory_root))

    # 统计数据
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model": agent_config["model"],
            "train_size": len(train_tasks),
            "tasks_planned": len(tasks_to_run),
            "start_offset": args.start,
        },
        "results": [],
        "stats": {
            "total": 0,
            "success": 0,
            "failed": 0,
            "skipped": 0,
            "error": 0,
        },
    }

    for i, task in enumerate(tasks_to_run):
        global_idx = args.start + i + 1
        print(f"[{global_idx}/{len(train_tasks)}] {task.task_id}")

        # 跳过已收集的任务
        if args.skip_existing and already_collected(task.task_id, train_dir):
            print(f"  → 已有轨迹，跳过")
            summary["stats"]["skipped"] += 1
            summary["results"].append({
                "task_id": task.task_id,
                "status": "skipped",
            })
            continue

        t_start = time.time()
        try:
            workspace_path = prepare_workspace(task)
            task_prompt = build_task_prompt(task)
            result = agent.run(
                task_id=task.task_id,
                task_description=task_prompt,
                benchmark="swebench_lite",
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
                "patch_bytes": len(result.final_patch),
                "elapsed_s": round(elapsed, 1),
                "error": result.error,
            })
            print(f"  → {status} | {result.total_steps} 步 | {elapsed:.0f}s | "
                  f"patch={len(result.final_patch)}B")

        except Exception as e:
            elapsed = time.time() - t_start
            summary["stats"]["error"] += 1
            summary["stats"]["total"] += 1
            summary["results"].append({
                "task_id": task.task_id,
                "status": "error",
                "elapsed_s": round(elapsed, 1),
                "error": str(e),
            })
            print(f"  → [异常] {e}")

    # 写入汇总
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary_path = trajectory_root / "collection_summary.json"

    # 合并之前的汇总（如果存在）
    if summary_path.exists():
        with open(summary_path) as f:
            prev = json.load(f)
        prev_results = prev.get("results", [])
        existing_ids = {r["task_id"] for r in prev_results}
        for r in summary["results"]:
            if r["task_id"] not in existing_ids:
                prev_results.append(r)
        summary["results"] = prev_results
        # 重新统计
        for key in ("total", "success", "failed", "skipped", "error"):
            summary["stats"][key] = sum(
                1 for r in prev_results if r.get("status") == key
                or (key == "total" and r.get("status") not in ("skipped",))
            )

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总
    stats = summary["stats"]
    print()
    print("=" * 50)
    print(f"本次收集完成")
    print(f"  成功：{stats['success']}")
    print(f"  失败：{stats['failed']}")
    print(f"  跳过：{stats['skipped']}")
    print(f"  异常：{stats['error']}")
    print(f"  汇总：{summary_path}")


if __name__ == "__main__":
    main()
