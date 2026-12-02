"""Collect training trajectories from multiple benchmarks.

Usage:
    uv run python scripts/collect_diverse_trajectories.py \
        --benchmarks tau_bench_airline intercode_bash \
        --split train \
        --max-tasks 50 \
        --out-dir data/trajectories

This script runs the Act Agent on tasks from the specified benchmarks and
saves JSONL trajectory files for use by the Skills Evolution Pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from mica.act_agent.act_agent import ActAgent
from mica.benchmark import InterCodeBash, MultiSplitsManager, TauBenchAirline
from mica.benchmark.base_benchmark import BaseBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
log = logging.getLogger("collect_diverse_trajectories")


BENCHMARK_REGISTRY: dict[str, type[BaseBenchmark]] = {
    "tau_bench_airline": TauBenchAirline,
    "intercode_bash": InterCodeBash,
}


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_act_agent_config(cfg: dict) -> dict:
    """Flatten act_agent section into the dict ActAgent expects."""
    act_cfg = cfg.get("llm", {}).get("act_agent", {})
    return {
        "model": act_cfg.get("model", ""),
        "base_url": act_cfg.get("base_url", ""),
        "api_key": act_cfg.get("api_key", "token-mica"),
        "max_tokens": act_cfg.get("max_tokens", 4096),
        "temperature": act_cfg.get("temperature", 0.0),
        **{k: v for k, v in cfg.items() if k not in ("llm",)},
    }


def collect_for_benchmark(
    bench_name: str,
    split: str,
    max_tasks: int,
    agent: ActAgent,
    out_dir: Path,
) -> list[dict]:
    bench_cls = BENCHMARK_REGISTRY[bench_name]

    if bench_name == "tau_bench_airline":
        bench = bench_cls(
            data_dir="data/tau_bench",
            splits_file="data/multi_splits.json",
        )
    elif bench_name == "intercode_bash":
        bench = bench_cls(
            data_dir="data/intercode",
            splits_file="data/multi_splits.json",
        )
    else:
        raise ValueError(f"Unknown benchmark: {bench_name}")

    tasks = bench.get_train_tasks() if split == "train" else bench.get_test_tasks()
    if max_tasks > 0:
        tasks = tasks[:max_tasks]

    log.info("Collecting %d tasks from %s (%s split)", len(tasks), bench_name, split)
    results = []
    for i, task in enumerate(tasks, 1):
        log.info("[%d/%d] %s", i, len(tasks), task.task_id)
        try:
            result = agent.run(
                task_id=task.task_id,
                task_description=task.description,
                benchmark=bench_name,
                workspace=None,
                split=split,
            )
            results.append({
                "task_id": task.task_id,
                "benchmark": bench_name,
                "split": split,
                "success": result.success,
                "steps": result.total_steps,
                "trajectory_path": result.trajectory_path,
                "error": result.error,
            })
            log.info(
                "  %s success=%s steps=%d",
                task.task_id, result.success, result.total_steps,
            )
        except Exception as e:
            log.warning("  %s FAILED: %s", task.task_id, e)
            results.append({
                "task_id": task.task_id,
                "benchmark": bench_name,
                "split": split,
                "success": False,
                "error": str(e),
            })

    # Save per-benchmark summary
    summary_path = out_dir / f"{bench_name}_{split}_collection_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Summary saved → %s", summary_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect diverse trajectories")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(BENCHMARK_REGISTRY),
        choices=list(BENCHMARK_REGISTRY),
        help="Benchmarks to collect from",
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "test"], help="Dataset split"
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=50,
        help="Max tasks per benchmark (0 = all)",
    )
    parser.add_argument(
        "--out-dir", default="data/trajectories", help="Output directory"
    )
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent_cfg = build_act_agent_config(cfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = ActAgent(agent_cfg, trajectory_dir=args.out_dir)

    all_results = []
    for bench_name in args.benchmarks:
        results = collect_for_benchmark(
            bench_name=bench_name,
            split=args.split,
            max_tasks=args.max_tasks,
            agent=agent,
            out_dir=out_dir,
        )
        all_results.extend(results)

    total = len(all_results)
    successes = sum(1 for r in all_results if r.get("success"))
    log.info(
        "Done — %d tasks across %d benchmarks, %d/%d success",
        total, len(args.benchmarks), successes, total,
    )


if __name__ == "__main__":
    main()
