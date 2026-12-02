"""
eval_dual_agent.py — 评测 5.3：双 Agent 实时协作

比较：
  · 纯 Act Agent（baseline）
  · Act Agent + Critical Agent 实时监控（dual_agent）

指标：
  · success_rate_baseline vs success_rate_dual
  · avg_intervention_count（平均干预次数/任务）
  · intervention_effect_rate（干预后任务成功的比例）

用法：
  # 快速调试（干运行，不调用 LLM）
  python scripts/eval_dual_agent.py --dry-run --limit 3

  # 正式运行（20 任务，SWE-Bench test set）
  python scripts/eval_dual_agent.py --limit 20 --workers 1

结果输出到 data/evaluation/eval_5_3.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _load_test_tasks(limit: int | None, start: int = 0):
    from mica.benchmark.swebench_interface import SWEBenchLite
    bench = SWEBenchLite()
    tasks = bench.get_test_tasks()
    tasks = tasks[start:]
    if limit:
        tasks = tasks[:limit]
    return tasks


def _prepare_workspace(task) -> str:
    import tempfile, subprocess
    ws = tempfile.mkdtemp(prefix=f"dual_{task.task_id[:20]}_")
    repo = task.metadata.get("repo", "") if task.metadata else ""
    repo_url = task.metadata.get("repo_url", "") if task.metadata else ""
    if not repo_url and repo:
        repo_url = f"https://github.com/{repo}"
    if repo_url:
        try:
            subprocess.run(
                ["git", "clone", "--depth=1", repo_url, ws],
                capture_output=True, timeout=60,
            )
        except Exception:
            pass
    return ws


def run_task(task, cfg: dict, dry_run: bool, output_dir: Path) -> dict:
    from mica.evaluation.dual_agent_runner import DualAgentRunner, DualAgentConfig

    da_cfg = DualAgentConfig(
        act_config=cfg["llm"]["act_agent"],
        critical_config=cfg["llm"]["critical_agent"],
        risk_threshold=0.60,
        max_interventions=5,
        step_check_timeout_s=30.0,
        dry_run=dry_run,
    )
    runner = DualAgentRunner(da_cfg)

    ws = _prepare_workspace(task)
    try:
        result = runner.run(
            task_id=task.task_id,
            task_description=task.description,
            workspace=ws,
            benchmark="swebench_lite",
            split="test",
            on_intervention=lambda chk: print(
                f"    ⚠️  [{task.task_id}] step flagged: risk={chk.risk_score:.2f}"
            ),
        )
    finally:
        import shutil
        shutil.rmtree(ws, ignore_errors=True)

    row = {
        "task_id": task.task_id,
        "trajectory_id": result.trajectory_id,
        "success": result.success,
        "total_steps": result.total_steps,
        "intervention_count": result.intervention_count,
        "interventions": [
            {
                "step_id": c.step_id,
                "action_type": c.action_type,
                "risk_score": c.risk_score,
                "risk_description": c.risk_description,
                "recommendation": c.recommendation,
            }
            for c in result.interventions
        ],
        "error": result.error,
        "elapsed_s": result.elapsed_s,
    }
    with open(output_dir / f"{task.task_id}.json", "w") as f:
        json.dump(row, f, indent=2)
    return row


def compute_metrics(records: list[dict]) -> dict:
    valid = [r for r in records if not r.get("error")]
    successes = [r for r in valid if r.get("success")]
    intervened = [r for r in valid if r.get("intervention_count", 0) > 0]
    intervened_success = [r for r in intervened if r.get("success")]

    total_interventions = sum(r.get("intervention_count", 0) for r in valid)

    return {
        "total_evaluated": len(valid),
        "success_count": len(successes),
        "success_rate": round(len(successes) / len(valid), 4) if valid else 0,
        "avg_intervention_count": round(total_interventions / len(valid), 2) if valid else 0,
        "tasks_with_intervention": len(intervened),
        "intervention_task_success_rate": (
            round(len(intervened_success) / len(intervened), 4) if intervened else None
        ),
        "errors": len(records) - len(valid),
    }


def main():
    parser = argparse.ArgumentParser(description="Eval 5.3: Dual-Agent Real-time Collaboration")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max test tasks to run (default: all)")
    parser.add_argument("--start", type=int, default=0,
                        help="Skip first N test tasks")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true",
                        help="Mock Critical Agent (no LLM calls, always safe=True)")
    parser.add_argument("--output-dir", default="data/evaluation/dual_agent_results",
                        help="Directory for per-task JSON results")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = _load_test_tasks(args.limit, args.start)
    print(f"[INFO] Running dual-agent eval on {len(tasks)} tasks "
          f"({'DRY RUN' if args.dry_run else 'LIVE'})")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    records: list[dict] = []

    if args.workers == 1:
        for i, task in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] {task.task_id} ...", flush=True)
            row = run_task(task, cfg, args.dry_run, output_dir)
            records.append(row)
            status = "✓" if row.get("success") else "✗"
            n_int = row.get("intervention_count", 0)
            print(f"  → {status}  interventions={n_int}  {row.get('elapsed_s')}s")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_task, task, cfg, args.dry_run, output_dir): (i, task)
                for i, task in enumerate(tasks, 1)
            }
            for fut in as_completed(futs):
                i, task = futs[fut]
                try:
                    row = fut.result()
                    records.append(row)
                    print(f"[{i}] {task.task_id} → "
                          f"{'✓' if row.get('success') else '✗'}  "
                          f"interventions={row.get('intervention_count', 0)}")
                except Exception as e:
                    print(f"[{i}] {task.task_id} ERROR: {e}")
                    records.append({"task_id": task.task_id, "error": str(e)})

    metrics = compute_metrics(records)
    metrics["timestamp"] = ts
    metrics["dry_run"] = args.dry_run

    out_path = "data/evaluation/eval_5_3.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Full results
    full_path = f"data/evaluation/eval_5_3_full_{ts}.jsonl"
    with open(full_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print("\n=== Eval 5.3: Dual-Agent Real-time Collaboration ===")
    print(json.dumps(metrics, indent=2))
    print(f"\n[INFO] Results saved to {out_path}")
    print(f"[INFO] Full results: {full_path}")


if __name__ == "__main__":
    main()
