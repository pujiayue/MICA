"""
run_critical_pipeline.py — Stage 3.4：Critical Agent 端到端 Pipeline

训练模式（evolve）：
  · 加载 train 失败轨迹 + train_labeled.jsonl（ground truth error_step_id）
  · CriticalAgent.evolve() → 机制分析 + 技能进化
  · Judge LLM 评判预测准确性
  · 成功时更新 skills library

评测模式（eval）：
  · 无 ground truth，CriticalAgent.analyze() 自主定位错误步
  · 输出预测结果，供 eval_location_accuracy.py 评估

用法：
  # 训练模式（进化 skills）
  python scripts/run_critical_pipeline.py --mode evolve --limit 20
  # 评测模式（无 ground truth）
  python scripts/run_critical_pipeline.py --mode eval --limit 20
  # 指定 library
  python scripts/run_critical_pipeline.py --mode evolve --library data/skills/library_diverse.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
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


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_critical_agent(cfg: dict, skills_dir: str = "data/critical_agent_skills",
                         library_path: str = "data/skills/library_diverse.json"):
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.skills.gep_bridge import GEPRuntime
    from mica.skills.llm_client import make_llm_client

    probes = ProbeToolRegistry()
    _hook_dir = "/new_disk1/jiayue_pu_data/code_ready/vLLM-Hook"
    _model_name = "Qwen3.6-35B-A3B"
    # Pass API config so LogitsEntropyProbe can call existing vLLM instead of loading a new model.
    _llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    _probe_config = {
        "base_url": _llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": _llm_cfg.get("api_key", "token-mica"),
        "served_model_name": _model_name,
    }
    try:
        from mica.probes.attention_probe import AttentionProbe
        from mica.probes.logits_probe import LogitsEntropyProbe
        from mica.probes.hidden_state_probe import HiddenStateProbe
        probes.register(AttentionProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        probes.register(LogitsEntropyProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        probes.register(HiddenStateProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        print("[INFO] Probes registered (LogitsProbe uses vLLM API; Attention/Hidden fall back to mock)")
    except Exception as e:
        print(f"[WARN] probe registration skipped: {e}")

    # SkillManager 从目录读取（skills/skill_xxx/ 结构）
    skills = SkillManager(skills_dir=skills_dir)
    kb = MIKnowledgeBase(root_dir="knowledge_base")
    memory = ContrastiveMemory(memory_dir="data/contrastive_memory")

    # GEPRuntime：基于 evolver GEP 协议的 Gene 进化引擎
    gep_runtime = None
    gep_events_path = "data/gep/events.jsonl"
    if Path(library_path).exists():
        try:
            llm_cfg = cfg.get("llm", {}).get("act_agent", {})
            # Strip LiteLLM provider prefix (e.g. "openai/") — vLLM uses bare model name
            raw_model = llm_cfg.get("model", "Qwen3.6-35B-A3B")
            gep_model = raw_model.split("/", 1)[-1] if "/" in raw_model else raw_model
            llm = make_llm_client(
                model=gep_model,
                base_url=llm_cfg.get("base_url", "http://localhost:8000/v1"),
                api_key=llm_cfg.get("api_key", "token-mica"),
            )
            gep_runtime = GEPRuntime.create(
                library_path=library_path,
                events_path=gep_events_path,
                llm=llm,
            )
            print(f"[GEP] Runtime initialized: {library_path} → {gep_events_path}")
        except Exception as e:
            print(f"[WARN] GEPRuntime init failed (GEP disabled): {e}")
    else:
        print(f"[WARN] GEP library not found at {library_path}, GEP disabled")

    agent = CriticalAgent(
        config=cfg["llm"]["critical_agent"],
        probe_registry=probes,
        skill_manager=skills,
        knowledge_base=kb,
        contrastive_memory=memory,
        judge_config=cfg["llm"]["judge"],
        log_dir="logs/phase3_skill_evolution",
        gep_runtime=gep_runtime,
    )
    return agent, skills


def load_labels(label_path: str = "data/labeled/train_labeled.jsonl") -> dict[str, dict]:
    """Return {trajectory_id: label_dict}."""
    labels: dict[str, dict] = {}
    p = Path(label_path)
    if not p.exists():
        return labels
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                labels[obj["trajectory_id"]] = obj
    return labels


def collect_failed_trajectories(traj_dir: str, labels: dict[str, dict], limit: int | None):
    """Return list of (traj_path, label_or_None) for failed trajectories."""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    pairs: list[tuple[Path, dict | None]] = []
    traj_dir_path = Path(traj_dir)
    files = sorted(traj_dir_path.glob("*.jsonl"))

    for fp in files:
        if limit and len(pairs) >= limit:
            break
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if meta.success:
            continue  # skip successful trajectories
        label = labels.get(meta.trajectory_id)
        pairs.append((fp, label))

    return pairs


def run_evolve_mode(
    agent,
    pairs: list,
    output_path: str,
    workers: int = 1,
    skip_existing: bool = True,
) -> dict:
    """Evolve mode: provide ground truth, judge CriticalAgent predictions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results
    existing_ids: set[str] = set()
    if skip_existing and output_path.exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    existing_ids.add(obj.get("trajectory_id", ""))
        print(f"[INFO] Skipping {len(existing_ids)} already-processed trajectories")

    to_process = [
        (fp, label) for fp, label in pairs
        if label is not None  # need ground truth in evolve mode
    ]
    unlabeled = sum(1 for _, label in pairs if label is None)
    if unlabeled:
        print(f"[WARN] {unlabeled} trajectories have no labels, skipped in evolve mode")

    results: list[dict] = []
    counters: Counter = Counter()
    write_lock = __import__("threading").Lock()

    def process_one(fp: Path, label: dict) -> dict:
        traj_id = label["trajectory_id"]
        if traj_id in existing_ids:
            return {"skipped": True, "trajectory_id": traj_id}

        t0 = time.time()
        try:
            result = agent.evolve(
                trajectory_path=str(fp),
                error_step_id=label["error_step_id"],
                ground_truth_error_type=label["error_type"],
            )
            row = {
                "trajectory_id": traj_id,
                "task_id": label.get("task_id", ""),
                "error_step_id": label["error_step_id"],
                "gt_error_type": label["error_type"],
                "predicted_step_id": result.predicted_step_id,
                "predicted_error_type": result.predicted_error_type,
                "skill_decision": result.skill_decision,
                "skill_used": result.skill_used,
                "judge_correct": result.judge_correct,
                "judge_score": result.judge_score,
                "confidence": result.confidence,
                "elapsed_s": round(time.time() - t0, 1),
            }
            row["step_match"] = (
                result.predicted_step_id == label["error_step_id"]
                if result.predicted_step_id else False
            )
        except Exception as e:
            row = {
                "trajectory_id": traj_id,
                "task_id": label.get("task_id", ""),
                "error": str(e),
                "elapsed_s": round(time.time() - t0, 1),
            }

        with write_lock:
            with open(output_path, "a") as f:
                f.write(json.dumps(row) + "\n")

        return row

    total = len(to_process)
    print(f"[INFO] Processing {total} labeled failed trajectories (evolve mode)")

    if workers == 1:
        for i, (fp, label) in enumerate(to_process, 1):
            row = process_one(fp, label)
            if not row.get("skipped"):
                results.append(row)
                status = "✓ judge_correct" if row.get("judge_correct") else "✗ incorrect"
                print(f"[{i}/{total}] {label.get('task_id','')} → {status} ({row.get('elapsed_s',0)}s)")
            counters.update({"processed": 1})
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(process_one, fp, label): i
                    for i, (fp, label) in enumerate(to_process, 1)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    row = fut.result()
                    if not row.get("skipped"):
                        results.append(row)
                        print(f"[{i}/{total}] done, judge_correct={row.get('judge_correct')}")
                except Exception as e:
                    print(f"[{i}/{total}] ERROR: {e}")
                counters.update({"processed": 1})

    # Summary
    valid = [r for r in results if "error" not in r]
    correct = sum(1 for r in valid if r.get("judge_correct"))
    step_match = sum(1 for r in valid if r.get("step_match"))
    skill_decisions = Counter(r.get("skill_decision") for r in valid)

    summary = {
        "mode": "evolve",
        "total_processed": len(results),
        "judge_correct": correct,
        "judge_correct_rate": round(correct / len(valid), 3) if valid else 0,
        "step_match": step_match,
        "step_match_rate": round(step_match / len(valid), 3) if valid else 0,
        "skill_decisions": dict(skill_decisions),
        "errors": sum(1 for r in results if "error" in r),
    }
    print("\n=== Evolve Mode Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def run_eval_mode(
    agent,
    pairs: list,
    output_path: str,
    workers: int = 1,
    skip_existing: bool = True,
) -> dict:
    """Eval mode: no ground truth, Critical Agent locates error independently."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    if skip_existing and output_path.exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    existing_ids.add(obj.get("trajectory_id", ""))

    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    write_lock = __import__("threading").Lock()
    results: list[dict] = []

    def process_one(fp: Path, label: dict | None) -> dict:
        try:
            meta, _ = TrajectoryRecorder.load(str(fp))
        except Exception as e:
            return {"error": str(e), "trajectory_path": str(fp)}

        traj_id = meta.trajectory_id
        if traj_id in existing_ids:
            return {"skipped": True, "trajectory_id": traj_id}

        t0 = time.time()
        try:
            result = agent.analyze(trajectory_path=str(fp))
            row = {
                "trajectory_id": traj_id,
                "task_id": meta.task_id,
                "predicted_step_id": result.predicted_step_id,
                "predicted_error_type": result.predicted_error_type,
                "confidence": result.confidence,
                "skill_decision": result.skill_decision,
                "skill_used": result.skill_used,
                "elapsed_s": round(time.time() - t0, 1),
            }
            # If we have ground truth label, add for offline accuracy calculation
            if label:
                row["gt_step_id"] = label["error_step_id"]
                row["gt_error_type"] = label["error_type"]
                row["step_match"] = (result.predicted_step_id == label["error_step_id"])
        except Exception as e:
            row = {
                "trajectory_id": traj_id,
                "task_id": meta.task_id,
                "error": str(e),
                "elapsed_s": round(time.time() - t0, 1),
            }

        with write_lock:
            with open(output_path, "a") as f:
                f.write(json.dumps(row) + "\n")

        return row

    total = len(pairs)
    print(f"[INFO] Processing {total} failed trajectories (eval mode)")

    if workers == 1:
        for i, (fp, label) in enumerate(pairs, 1):
            row = process_one(fp, label)
            if not row.get("skipped"):
                results.append(row)
                step_info = (
                    f"pred={str(row.get('predicted_step_id', 'None'))[:8]}"
                    if not row.get("error") else f"ERROR: {str(row['error'])[:50]}"
                )
                print(f"[{i}/{total}] {row.get('task_id','')} → {step_info}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(process_one, fp, label): i for i, (fp, label) in enumerate(pairs, 1)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    row = fut.result()
                    if not row.get("skipped"):
                        results.append(row)
                        print(f"[{i}/{total}] done")
                except Exception as e:
                    print(f"[{i}/{total}] ERROR: {e}")

    valid = [r for r in results if "error" not in r and not r.get("skipped")]
    labeled_valid = [r for r in valid if "gt_step_id" in r]
    step_match = sum(1 for r in labeled_valid if r.get("step_match"))

    summary = {
        "mode": "eval",
        "total_processed": len(valid),
        "errors": sum(1 for r in results if "error" in r),
        "with_gt_labels": len(labeled_valid),
        "step_match": step_match,
        "step_match_rate": round(step_match / len(labeled_valid), 3) if labeled_valid else None,
    }
    print("\n=== Eval Mode Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Critical Agent Pipeline (Stage 3.4)")
    parser.add_argument("--mode", choices=["evolve", "eval"], default="evolve",
                        help="evolve: training mode with judge; eval: test mode without GT")
    parser.add_argument("--traj-dir", default="data/trajectories/train",
                        help="Directory of trajectory JSONL files")
    parser.add_argument("--label-path", default="data/labeled/train_labeled.jsonl",
                        help="Labeled data with ground truth error_step_id")
    parser.add_argument("--skills-dir", default="data/critical_agent_skills",
                        help="Critical Agent skills directory (SkillManager format)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of trajectories (for debugging)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip already-processed trajectories")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[INFO] Mode: {args.mode}, Skills dir: {args.skills_dir}")
    print(f"[INFO] Traj dir: {args.traj_dir}, Labels: {args.label_path}")

    labels = load_labels(args.label_path)
    print(f"[INFO] Loaded {len(labels)} ground truth labels")

    pairs = collect_failed_trajectories(args.traj_dir, labels, args.limit)
    print(f"[INFO] Found {len(pairs)} failed trajectories")

    agent, skills = build_critical_agent(cfg, args.skills_dir)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = f"data/evaluation/critical_pipeline_{args.mode}_{ts}.jsonl"

    t_start = time.time()
    if args.mode == "evolve":
        summary = run_evolve_mode(agent, pairs, output_path, args.workers, args.skip_existing)
    else:
        summary = run_eval_mode(agent, pairs, output_path, args.workers, args.skip_existing)

    summary["output_path"] = output_path
    summary["elapsed_total_s"] = round(time.time() - t_start, 1)
    summary["skills_dir"] = args.skills_dir
    summary["timestamp"] = ts
    # SkillManager auto-saves each skill to disk on update/add; no explicit export needed
    if args.mode == "evolve":
        print(f"[INFO] Skills auto-saved to: {args.skills_dir}")

    summary_path = output_path.replace(".jsonl", "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[INFO] Results: {output_path}")
    print(f"[INFO] Summary: {summary_path}")
    print(f"[INFO] Total elapsed: {summary['elapsed_total_s']}s")


if __name__ == "__main__":
    main()
