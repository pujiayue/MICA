"""
eval_location_accuracy.py — 评测 5.1：Critical Agent 错误定位准确率

从 run_critical_pipeline.py --mode eval 的输出（或直接运行）计算：
  · precision@1：预测步 == ground truth 步的比率
  · precision@3：ground truth 在 top-3 候选步的比率（若 CA 输出多个候选）
  · MRR：Mean Reciprocal Rank（若有排序信息）
  · error_type 分类准确率

两种用法：
  # 从已有 run_critical_pipeline 输出文件计算指标（快速）
  python scripts/eval_location_accuracy.py --from-file data/evaluation/critical_pipeline_eval_XXXXXX.jsonl

  # 直接运行 Critical Agent 并评估（需要 vLLM 服务）
  python scripts/eval_location_accuracy.py --run-live --limit 50

结果输出到 data/evaluation/eval_5_1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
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


def compute_metrics(records: list[dict]) -> dict:
    """Compute location accuracy metrics from records with gt_step_id."""
    # Support both field name conventions from different scripts
    for r in records:
        if "error_step_id" in r and "gt_step_id" not in r:
            r["gt_step_id"] = r["error_step_id"]
        if "gt_error_type" in r and "gt_error_type" not in r:
            r["gt_error_type"] = r.get("gt_error_type", r.get("error_type", ""))
    labeled = [r for r in records if "gt_step_id" in r and not r.get("error")]
    if not labeled:
        return {"error": "no labeled records found"}

    # precision@1
    step_matches = [r for r in labeled if r.get("step_match")]
    p1 = len(step_matches) / len(labeled)

    # error_type accuracy
    type_matches = [r for r in labeled
                    if r.get("predicted_error_type") == r.get("gt_error_type")]
    type_acc = len(type_matches) / len(labeled)

    # MRR (simplified: reciprocal rank = 1 if step matches at rank 1, else 0)
    # We compute binary MRR since CA returns single prediction (not ranked list)
    mrr = p1  # with single-rank prediction, MRR == P@1

    # Per error_type breakdown
    by_type: dict[str, dict] = defaultdict(lambda: {"total": 0, "step_match": 0})
    for r in labeled:
        gt = r.get("gt_error_type", "other")
        by_type[gt]["total"] += 1
        if r.get("step_match"):
            by_type[gt]["step_match"] += 1

    per_type_p1 = {
        t: round(d["step_match"] / d["total"], 3)
        for t, d in by_type.items()
    }

    # Skill decision distribution
    skill_decisions = Counter(r.get("skill_decision") for r in labeled)

    return {
        "total_evaluated": len(labeled),
        "step_match_count": len(step_matches),
        "precision_at_1": round(p1, 4),
        "mrr": round(mrr, 4),
        "error_type_accuracy": round(type_acc, 4),
        "per_error_type_precision": per_type_p1,
        "skill_decisions": dict(skill_decisions),
        "avg_confidence": (
            round(sum(r.get("confidence", 0.0) for r in labeled) / len(labeled), 3)
            if labeled else None
        ),
    }


def eval_from_file(file_path: str) -> dict:
    """Compute metrics from an existing run_critical_pipeline output file."""
    records = []
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    metrics = compute_metrics(records)
    metrics["source_file"] = file_path
    metrics["total_records"] = len(records)
    return metrics


def eval_live(
    cfg: dict,
    traj_dir: str,
    label_path: str,
    library_path: str,
    limit: int | None,
    output_jsonl: str,
    skip_existing: bool = True,
) -> dict:
    """Run Critical Agent live and compute accuracy."""
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    probes = ProbeToolRegistry()
    _hook_dir = "/new_disk1/jiayue_pu_data/code_ready/vLLM-Hook"
    _model_name = "Qwen3.6-35B-A3B"
    try:
        from mica.probes.attention_probe import AttentionProbe
        from mica.probes.logits_probe import LogitsEntropyProbe
        from mica.probes.hidden_state_probe import HiddenStateProbe
        probes.register(AttentionProbe(hook_dir=_hook_dir, model_name=_model_name))
        probes.register(LogitsEntropyProbe(hook_dir=_hook_dir, model_name=_model_name))
        probes.register(HiddenStateProbe(hook_dir=_hook_dir, model_name=_model_name))
    except Exception as e:
        print(f"[WARN] probe registration: {e}")

    agent = CriticalAgent(
        config=cfg["llm"]["critical_agent"],
        probe_registry=probes,
        skill_manager=SkillManager(skills_dir=library_path),
        knowledge_base=MIKnowledgeBase(root_dir="knowledge_base"),
        contrastive_memory=ContrastiveMemory(memory_dir="data/contrastive_memory"),
        judge_config=cfg["llm"]["judge"],
        log_dir="logs/phase4_evaluation",
    )

    # Load labels
    labels: dict[str, dict] = {}
    lp = Path(label_path)
    if lp.exists():
        with open(lp) as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    labels[obj["trajectory_id"]] = obj

    # Collect test trajectories
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    if skip_existing and output_path.exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    existing_ids.add(json.loads(line).get("trajectory_id", ""))

    records: list[dict] = []
    processed = 0

    for fp in sorted(Path(traj_dir).glob("*.jsonl")):
        if limit and processed >= limit:
            break
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if meta.success:
            continue
        if meta.trajectory_id in existing_ids:
            continue

        label = labels.get(meta.trajectory_id)

        t0 = time.time()
        try:
            result = agent.analyze(trajectory_path=str(fp))
            row = {
                "trajectory_id": meta.trajectory_id,
                "task_id": meta.task_id,
                "predicted_step_id": result.predicted_step_id,
                "predicted_error_type": result.predicted_error_type,
                "confidence": result.confidence,
                "skill_decision": result.skill_decision,
                "elapsed_s": round(time.time() - t0, 1),
            }
            if label:
                row["gt_step_id"] = label["error_step_id"]
                row["gt_error_type"] = label["error_type"]
                row["step_match"] = (result.predicted_step_id == label["error_step_id"])
        except Exception as e:
            row = {
                "trajectory_id": meta.trajectory_id,
                "task_id": meta.task_id,
                "error": str(e),
                "elapsed_s": round(time.time() - t0, 1),
            }

        records.append(row)
        with open(output_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        processed += 1
        match_str = "✓" if row.get("step_match") else ("✗" if "gt_step_id" in row else "?")
        print(f"[{processed}] {meta.task_id} → {match_str} ({row.get('elapsed_s')}s)")

    return compute_metrics(records)


def main():
    parser = argparse.ArgumentParser(description="Eval 5.1: Error Location Accuracy")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--from-file", metavar="JSONL",
                     help="Compute metrics from existing run_critical_pipeline output")
    grp.add_argument("--run-live", action="store_true",
                     help="Run Critical Agent live (requires vLLM service)")
    parser.add_argument("--traj-dir", default="data/trajectories/train",
                        help="Trajectory directory (for --run-live)")
    parser.add_argument("--label-path", default="data/labeled/train_labeled.jsonl",
                        help="Ground truth labels (for computing accuracy)")
    parser.add_argument("--skills-dir", default="data/critical_agent_skills",
                        help="Critical Agent skills directory (SkillManager format)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if args.from_file:
        print(f"[INFO] Computing metrics from: {args.from_file}")
        metrics = eval_from_file(args.from_file)
    else:
        cfg = yaml.safe_load(open(args.config))
        out_jsonl = f"data/evaluation/eval_5_1_live_{ts}.jsonl"
        metrics = eval_live(
            cfg=cfg,
            traj_dir=args.traj_dir,
            label_path=args.label_path,
            library_path=args.skills_dir,
            limit=args.limit,
            output_jsonl=out_jsonl,
            skip_existing=True,
        )
        metrics["live_output"] = out_jsonl

    metrics["timestamp"] = ts

    out_path = "data/evaluation/eval_5_1.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Eval 5.1: Error Location Accuracy ===")
    print(json.dumps(metrics, indent=2))
    print(f"\n[INFO] Results saved to {out_path}")


if __name__ == "__main__":
    main()
