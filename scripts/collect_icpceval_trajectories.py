"""
批量收集 ICPC-Eval 竞赛编程任务轨迹。

使用方法：
    uv run python scripts/collect_icpceval_trajectories.py
    uv run python scripts/collect_icpceval_trajectories.py --limit 20 --language python
    uv run python scripts/collect_icpceval_trajectories.py --start 20  # 断点续跑

输出：
    data/trajectories/icpceval/{task_id}_{traj_id[:8]}.jsonl
    data/trajectories/icpceval/collection_summary_{timestamp}.json

说明：
    ICPC-Eval 是算法竞赛类任务，不需要 git worktree，agent 在临时目录中
    写代码文件，由脚本评测（编译 + 运行测试用例）。
"""

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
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


# ── Task prompt builder ───────────────────────────────────────────────────────

def build_task_prompt(task, language: str = "python") -> str:
    lang_map = {"python": "Python 3", "cpp": "C++17", "java": "Java 11"}
    lang_str = lang_map.get(language, language)
    filename_map = {"python": "solution.py", "cpp": "solution.cpp", "java": "Solution.java"}
    filename = filename_map.get(language, "solution.py")

    examples = task.metadata.get("examples", [])
    example_str = ""
    for i, ex in enumerate(examples[:2]):
        # test_cases may be list [input, output] or dict {"input":..., "output":...}
        if isinstance(ex, (list, tuple)):
            inp, out = (ex[0] if len(ex) > 0 else ""), (ex[1] if len(ex) > 1 else "")
        else:
            inp, out = ex.get("input", ""), ex.get("output", "")
        example_str += f"\n### Example {i+1}\nInput:\n{inp}\nOutput:\n{out}\n"

    time_limit_ms = task.metadata.get("time_limit_ms", 2000)
    memory_limit_mb = task.metadata.get("memory_limit_mb", 256)

    return f"""TASK: Solve the following competitive programming problem.

## Problem
{task.description}

## Constraints
- Time limit: {time_limit_ms}ms
- Memory limit: {memory_limit_mb}MB
{example_str}

## Instructions
1. Write your complete solution in **{lang_str}** as `{filename}` in the current directory.
2. Your solution must read from stdin and write to stdout.
3. Test your solution against the sample inputs above before submitting.
4. The solution will be evaluated against hidden test cases.
5. Do not use external libraries beyond the standard library.

Write the solution file now.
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
    parser = argparse.ArgumentParser(description="批量收集 ICPC-Eval 竞赛编程轨迹")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--language", default="python", choices=["python", "cpp", "java"],
                        help="解题语言（默认 python）")
    parser.add_argument("--start", type=int, default=0, help="从第 N 个任务开始")
    parser.add_argument("--limit", type=int, default=None, help="最多处理 N 个任务（默认全量）")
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
    out_dir = data_dir / "trajectories" / "icpceval"
    out_dir.mkdir(parents=True, exist_ok=True)

    from mica.benchmark.icpceval_interface import ICPCEvalInterface
    from mica.act_agent.act_agent import ActAgent

    print(f"[信息] 加载 ICPC-Eval 数据集...")
    bench = ICPCEvalInterface(
        data_dir=str(data_dir),
        preferred_language=args.language,
    )
    all_tasks = bench.get_train_tasks() + bench.get_test_tasks()

    tasks_to_run = all_tasks[args.start:]
    if args.limit is not None:
        tasks_to_run = tasks_to_run[: args.limit]

    print(f"[信息] 数据集总任务：{len(all_tasks)}")
    print(f"[信息] 本次计划处理：{len(tasks_to_run)}（start={args.start}, limit={args.limit}）")
    print(f"[信息] 解题语言：{args.language}")
    print(f"[信息] 轨迹保存目录：{out_dir}")
    print(f"[信息] 使用模型：{agent_config['model']}")
    print()

    agent = ActAgent(config=agent_config, trajectory_dir=str(data_dir / "trajectories"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "language": args.language,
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

        # 每个任务使用独立临时目录（算法竞赛不需要 git 仓库）
        workspace = tempfile.mkdtemp(prefix=f"mica_icpc_{task.task_id[:20]}_")

        t_start = time.time()
        try:
            task_prompt = build_task_prompt(task, language=args.language)
            result = agent.run(
                task_id=task.task_id,
                task_description=task_prompt,
                benchmark="icpceval",
                workspace=workspace,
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
            summary["results"].append({
                "task_id": task.task_id,
                "status": "error",
                "elapsed_s": round(elapsed, 1),
                "error": str(e),
            })
            print(f"  → [异常] {e}")
        finally:
            # 清理临时工作目录
            import shutil
            try:
                shutil.rmtree(workspace, ignore_errors=True)
            except Exception:
                pass

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary_path = out_dir / f"collection_summary_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    s = summary["stats"]
    print(f"\n=== 收集完成 ===")
    print(f"总计：{s['total']}  成功：{s['success']}  失败：{s['failed']}  跳过：{s['skipped']}  异常：{s['error']}")
    print(f"汇总保存：{summary_path}")


if __name__ == "__main__":
    main()
