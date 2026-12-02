"""
eval_replay_success.py — 评测 5.2：Critical Agent 定位后重跑成功率

流程：
  1. 读取 run_critical_pipeline --mode eval 的结果（predicted_step_id）
     或从 eval_5_1.json 中选出 step_match=True 的记录
  2. 对每条记录，调用 StepLevelReplayEngine：
     a. 回放到 error_step_id - 1
     b. 注入 corrective instruction（来自 Critical Agent 的 mechanism_explanation）
     c. 继续执行，判断是否成功
  3. 计算：
     · baseline_fail_rate（原始失败率）
     · replay_success_rate（干预后成功率）
     · delta = replay_success_rate - baseline_fail_rate

用法：
  # 从 eval_5.1 的 live 输出文件重跑
  python scripts/eval_replay_success.py --source data/evaluation/eval_5_1_live_XXXXXX.jsonl
  # 指定轨迹目录和标签
  python scripts/eval_replay_success.py --traj-dir data/trajectories/train --limit 20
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


def _build_corrective_instruction(task_description: str, error_type: str, explanation: str) -> str:
    """Build the corrective instruction to inject at the error step."""
    type_hints = {
        "wrong_tool_call": "Re-examine which tool is appropriate. Verify tool name and arguments before calling.",
        "missing_context": "First gather more context by reading relevant files before proceeding.",
        "hallucination": "Do not assume file contents. Read the actual file before making changes.",
        "incomplete_plan": "Break the task into smaller concrete steps. Verify each step before moving to next.",
        "wrong_file": "Double-check the file path. Run 'find' to locate the correct file first.",
        "other": "Reconsider the previous action and try a different approach.",
    }
    hint = type_hints.get(error_type, type_hints["other"])
    return (
        f"[Critical Agent Correction] The previous step contained a '{error_type}' error. "
        f"{hint}\n"
        f"Additional analysis: {explanation[:300] if explanation else 'No additional context.'}\n"
        f"Please continue the task with this correction in mind."
    )


def replay_with_correction(
    trajectory_path: str,
    error_step_id: str,
    error_type: str,
    explanation: str,
    task_description: str,
    output_dir: str,
) -> dict:
    """Run Step-Level Replay with corrective injection."""
    from mica.act_agent.replay_engine import StepLevelReplayEngine

    engine = StepLevelReplayEngine()
    corrective = _build_corrective_instruction(task_description, error_type, explanation)

    t0 = time.time()
    try:
        # Replay to step before error
        state = engine.replay_until(
            trajectory_path=trajectory_path,
            step_id=error_step_id,
            snapshot_workspace=True,
        )
        # Inject correction and continue
        result = engine.inject_and_continue(
            state=state,
            intervention=corrective,
            output_dir=output_dir,
        )
        return {
            "success": result.success,
            "steps": result.steps_taken,
            "elapsed_s": round(time.time() - t0, 1),
            "error": result.error,
        }
    except Exception as e:
        return {
            "success": False,
            "steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "error": str(e),
        }


def load_source_records(source_path: str) -> list[dict]:
    """Load records from a run_critical_pipeline or eval_5_1 output file."""
    records = []
    with open(source_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_trajectory_path(traj_id: str, traj_dirs: list[str]) -> str | None:
    """Find trajectory JSONL file by trajectory_id."""
    for d in traj_dirs:
        for fp in Path(d).glob("*.jsonl"):
            if traj_id in fp.name:
                return str(fp)
    # Slow path: scan all files
    for d in traj_dirs:
        for fp in Path(d).glob("*.jsonl"):
            try:
                with open(fp) as f:
                    first_line = f.readline()
                    if not first_line.strip():
                        continue
                    obj = json.loads(first_line)
                    if obj.get("trajectory_id") == traj_id or obj.get("meta", {}).get("trajectory_id") == traj_id:
                        return str(fp)
            except Exception:
                continue
    return None


def main():
    parser = argparse.ArgumentParser(description="Eval 5.2: Replay Success Rate")
    parser.add_argument("--source", metavar="JSONL",
                        help="Output from run_critical_pipeline or eval_location_accuracy --run-live")
    parser.add_argument("--traj-dirs", nargs="+",
                        default=["data/trajectories/train", "data/trajectories/test"],
                        help="Directories containing trajectory JSONL files")
    parser.add_argument("--output-dir", default="data/trajectories/replay_results",
                        help="Directory to store replay trajectories")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit to N replay attempts (for debugging)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--match-only", action="store_true",
                        help="Only replay trajectories where step_match=True")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if not args.source:
        # Find most recent eval_5_1 live file
        cands = sorted(Path("data/evaluation").glob("eval_5_1_live_*.jsonl"), reverse=True)
        if not cands:
            print("[ERROR] No source file found. Run eval_location_accuracy.py --run-live first.")
            sys.exit(1)
        args.source = str(cands[0])
        print(f"[INFO] Auto-selected source: {args.source}")

    records = load_source_records(args.source)
    print(f"[INFO] Loaded {len(records)} records from {args.source}")

    # Filter: skip errors, optionally only step_match=True
    candidates = [r for r in records if not r.get("error")]
    if args.match_only:
        candidates = [r for r in candidates if r.get("step_match")]
        print(f"[INFO] Filtered to {len(candidates)} step_match=True records")
    else:
        candidates = [r for r in candidates if r.get("predicted_step_id")]

    if args.limit:
        candidates = candidates[:args.limit]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = Path(f"data/evaluation/eval_5_2_{ts}.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    replay_dir = Path(args.output_dir)
    replay_dir.mkdir(parents=True, exist_ok=True)

    write_lock = __import__("threading").Lock()
    results: list[dict] = []

    def process_one(rec: dict, idx: int) -> dict:
        traj_id = rec.get("trajectory_id", "")
        traj_path = load_trajectory_path(traj_id, args.traj_dirs)
        if traj_path is None:
            return {"trajectory_id": traj_id, "error": "trajectory file not found", "idx": idx}

        # Use predicted or ground-truth step_id
        step_id = rec.get("predicted_step_id") or rec.get("gt_step_id")
        if not step_id:
            return {"trajectory_id": traj_id, "error": "no step_id", "idx": idx}

        row = {
            "trajectory_id": traj_id,
            "task_id": rec.get("task_id", ""),
            "error_step_id": step_id,
            "step_match": rec.get("step_match"),
            "predicted_error_type": rec.get("predicted_error_type", "other"),
        }

        replay_result = replay_with_correction(
            trajectory_path=traj_path,
            error_step_id=step_id,
            error_type=rec.get("predicted_error_type", "other"),
            explanation="",   # mechanism_explanation not stored in source file
            task_description=rec.get("task_id", ""),
            output_dir=str(replay_dir),
        )
        row.update(replay_result)

        with write_lock:
            with open(output_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    total = len(candidates)
    print(f"[INFO] Replaying {total} trajectories with corrections")

    if args.workers == 1:
        for i, rec in enumerate(candidates, 1):
            row = process_one(rec, i)
            results.append(row)
            status = "✓" if row.get("success") else f"✗ ({row.get('error','')[:30]})"
            print(f"[{i}/{total}] {row.get('task_id','')} → {status}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_one, rec, i): i for i, rec in enumerate(candidates, 1)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    row = fut.result()
                    results.append(row)
                    print(f"[{i}/{total}] done, success={row.get('success')}")
                except Exception as e:
                    print(f"[{i}/{total}] ERROR: {e}")

    # Metrics
    valid = [r for r in results if not r.get("error")]
    successes = [r for r in valid if r.get("success")]
    match_successes = [r for r in successes if r.get("step_match")]

    metrics = {
        "total_replayed": len(valid),
        "replay_success_count": len(successes),
        "replay_success_rate": round(len(successes) / len(valid), 4) if valid else 0,
        "among_step_match_replays": {
            "total": sum(1 for r in valid if r.get("step_match")),
            "success": len(match_successes),
            "rate": round(len(match_successes) / max(1, sum(1 for r in valid if r.get("step_match"))), 4),
        },
        "errors": sum(1 for r in results if r.get("error")),
        "source": args.source,
        "timestamp": ts,
    }

    out_path = "data/evaluation/eval_5_2.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Eval 5.2: Replay Success Rate ===")
    print(json.dumps(metrics, indent=2))
    print(f"\n[INFO] Results saved to {out_path}")


if __name__ == "__main__":
    main()
