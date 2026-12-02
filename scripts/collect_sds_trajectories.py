"""
批量收集 SimpleDeepSearcher (SDS) 多跳问答轨迹。

使用方法：
    uv run python scripts/collect_sds_trajectories.py
    uv run python scripts/collect_sds_trajectories.py --limit 50
    uv run python scripts/collect_sds_trajectories.py --start 50  # 断点续跑

输出：
    data/trajectories/sds/{task_id}_{traj_id[:8]}.jsonl
    data/trajectories/sds/collection_summary_{timestamp}.json

说明：
    SDS 是多跳问答任务，Act Agent 通过 web_search 工具检索信息并生成答案。
    评估方式：答案与 gold_answer 的 token F1 / exact match。
"""

import argparse
import json
import os
import sys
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

def build_task_prompt(task) -> str:
    return f"""TASK: Answer the following question by searching the web.

## Question
{task.description}

## Instructions
1. Use the web_search tool to find relevant information.
2. For multi-hop questions, search each sub-question separately.
3. Synthesize the search results to form a concise, accurate answer.
4. Write your final answer as a single short phrase or sentence.
5. Use the task_complete tool with your final answer when done.

Search for information and answer the question.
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
    parser = argparse.ArgumentParser(description="批量收集 SimpleDeepSearcher 轨迹")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", type=int, default=0, help="从第 N 个任务开始")
    parser.add_argument("--limit", type=int, default=100, help="最多处理 N 个任务（默认100）")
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
    out_dir = data_dir / "trajectories" / "sds"
    out_dir.mkdir(parents=True, exist_ok=True)

    from mica.benchmark.simpledeepsearcher_interface import SimpleDeepSearcherInterface
    from mica.act_agent.act_agent import ActAgent

    print(f"[信息] 加载 SimpleDeepSearcher 数据集...")
    bench = SimpleDeepSearcherInterface(data_dir=str(data_dir))
    all_tasks = bench.get_train_tasks() + bench.get_test_tasks()

    tasks_to_run = all_tasks[args.start:]
    if args.limit is not None:
        tasks_to_run = tasks_to_run[: args.limit]

    print(f"[信息] 数据集总任务：{len(all_tasks)}")
    print(f"[信息] 本次计划处理：{len(tasks_to_run)}（start={args.start}, limit={args.limit}）")
    print(f"[信息] 轨迹保存目录：{out_dir}")
    print(f"[信息] 使用模型：{agent_config['model']}")
    print(f"[信息] Web Search: DuckDuckGo（无需 API key）")
    print()

    agent = ActAgent(config=agent_config, trajectory_dir=str(data_dir / "trajectories"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": {"model": agent_config["model"], "tasks_planned": len(tasks_to_run)},
        "results": [],
        "stats": {"total": 0, "success": 0, "failed": 0, "skipped": 0, "error": 0},
    }

    for i, task in enumerate(tasks_to_run):
        global_idx = args.start + i + 1
        gold = task.metadata.get("gold_answer", "")
        print(f"[{global_idx}/{len(all_tasks)}] {task.task_id} | gold: {gold[:40]}")

        if args.skip_existing and already_collected(task.task_id, out_dir):
            print(f"  → 已有轨迹，跳过")
            summary["stats"]["skipped"] += 1
            summary["results"].append({"task_id": task.task_id, "status": "skipped"})
            continue

        t_start = time.time()
        try:
            task_prompt = build_task_prompt(task)
            result = agent.run(
                task_id=task.task_id,
                task_description=task_prompt,
                benchmark="simpledeepsearcher",   # 触发 web_search 工具
                workspace=None,                   # 不需要 workspace
                split="train",
            )
            elapsed = time.time() - t_start
            status = "success" if result.success else "failed"
            summary["stats"][status] += 1
            summary["stats"]["total"] += 1
            summary["results"].append({
                "task_id": task.task_id,
                "gold_answer": gold,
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
