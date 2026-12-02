"""
prepare_mi_quality_input.py — TODO 4.3.2c 数据准备

对 E36 的 9 个成功 case + 10 个典型失败 case 运行 CriticalAgent.analyze()，
将结果整理成 eval_mi_quality.py 所需的输入 JSON 格式。

输出格式（每条记录）：
{
  "task_id": str,
  "split": "success" | "failure",
  "analysis": {
    "predicted_step_id": str | null,
    "predicted_error_type": str | null,
    "tracer_mistake_reason": str | null,
    "trajectory_snippet": str,     # 轨迹前几步的文本摘要（供 judge 参考）
  },
  "feedback": str,
  "ground_truth": {
    "error_step_id": str | null,   # 成功 case 为 null
    "error_type": str | null,
  }
}

用法：
  python scripts/prepare_mi_quality_input.py
  python scripts/prepare_mi_quality_input.py --dry-run
  python scripts/prepare_mi_quality_input.py --output data/mi_quality_input.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# ---------------------------------------------------------------------------
# E36 成功任务列表（来自 EXPERIMENTS.md § E36）
# ---------------------------------------------------------------------------

E36_SUCCESS_TASKS = [
    "django__django-11910",
    "django__django-13265",
    "django__django-14672",
    "django__django-14915",
    "django__django-15061",
    "django__django-16041",
    "django__django-16139",
    "matplotlib__matplotlib-24149",
    "psf__requests-2674",
]

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _build_critical_agent(cfg: dict):
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory

    return CriticalAgent(
        cfg,
        ProbeToolRegistry(),
        SkillManager(skills_dir=cfg.get("skills_root_dir", "data/skills")),
        MIKnowledgeBase(
            root_dir=(
                cfg.get("knowledge_base", {}).get("root_dir", "knowledge_base")
                if isinstance(cfg.get("knowledge_base"), dict) else "knowledge_base"
            )
        ),
        ContrastiveMemory(memory_dir=cfg.get("contrastive_memory_dir", "data/contrastive_memory")),
    )


def _format_trajectory_snippet(steps, max_steps: int = 5) -> str:
    """取前 max_steps 步生成可读摘要，供 LLM judge 理解上下文。"""
    lines = []
    for s in steps[:max_steps]:
        action_text = (s.action_content or "").strip()[:300]
        obs_text = (s.observation or "").strip()[:150]
        lines.append(f"[Step {s.step_index}] action_type={s.action_type}")
        lines.append(f"  action: {action_text}")
        if obs_text:
            lines.append(f"  obs: {obs_text}")
    if len(steps) > max_steps:
        lines.append(f"  ... ({len(steps) - max_steps} more steps)")
    return "\n".join(lines)


def resolve_traj(task_id: str, traj_dir: Path) -> Path | None:
    candidates = list(traj_dir.glob(f"{task_id}_*.jsonl"))
    return candidates[0] if candidates else None


def load_failure_ground_truth(label_path: Path) -> dict[str, dict]:
    """从 train_labeled.jsonl 加载失败任务的 ground truth。"""
    gt: dict[str, dict] = {}
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error_step_id"):
                gt[obj["task_id"]] = {
                    "error_step_id": obj["error_step_id"],
                    "error_type": obj.get("error_type", ""),
                }
    return gt


def run_single(task_id: str, traj_path: Path, ca, split: str, gt: dict) -> dict | None:
    """对单个任务运行 CA 分析，返回格式化记录。"""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    try:
        meta, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        print(f"  [skip] {task_id}: load error: {e}")
        return None

    if not steps:
        print(f"  [skip] {task_id}: empty trajectory")
        return None

    try:
        analysis = ca.analyze(str(traj_path))
    except Exception as e:
        print(f"  [error] {task_id}: analyze error: {e}")
        return None

    try:
        feedback = ca.generate_act_feedback(str(traj_path), analysis)
    except Exception as e:
        feedback = f"[feedback error: {e}]"

    snippet = _format_trajectory_snippet(steps, max_steps=6)

    return {
        "task_id": task_id,
        "split": split,
        "analysis": {
            "predicted_step_id":    analysis.predicted_step_id,
            "predicted_error_type": analysis.predicted_error_type,
            "tracer_mistake_reason": analysis.tracer_mistake_reason,
            "trajectory_snippet":   snippet,
        },
        "feedback": feedback,
        "ground_truth": {
            "error_step_id": gt.get("error_step_id"),
            "error_type":    gt.get("error_type"),
        },
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="为 eval_mi_quality.py 准备 CA 分析结果")
    p.add_argument("--config",       default="config.yaml")
    p.add_argument("--traj-dir",     default="data/trajectories/train")
    p.add_argument("--label-path",   default="data/labeled/train_labeled.jsonl")
    p.add_argument("--output",       default="data/mi_quality_input.json")
    p.add_argument("--n-failure",    type=int, default=10, help="失败 case 数量（默认 10）")
    p.add_argument("--dry-run",      action="store_true")
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    import yaml
    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)
    config = {**raw_cfg.get("llm", {}).get("critical_agent", {}), **raw_cfg}
    config.pop("llm", None)

    traj_dir   = Path(args.traj_dir)
    label_path = Path(args.label_path)

    # 加载失败任务 ground truth
    failure_gt = load_failure_ground_truth(label_path)

    # 选 10 个有轨迹的典型失败任务
    failure_tasks = []
    for tid, gt_info in failure_gt.items():
        traj = resolve_traj(tid, traj_dir)
        if traj:
            failure_tasks.append((tid, traj, gt_info))
        if len(failure_tasks) >= args.n_failure:
            break

    # 成功任务（ground truth 均为 null）
    success_tasks = []
    for tid in E36_SUCCESS_TASKS:
        traj = resolve_traj(tid, traj_dir)
        if traj:
            success_tasks.append((tid, traj, {}))

    print(f"[prepare] 成功 case: {len(success_tasks)}, 失败 case: {len(failure_tasks)}")

    if args.dry_run:
        print("\n成功任务:")
        for tid, traj, _ in success_tasks:
            print(f"  {tid}  traj={traj.name}")
        print("\n失败任务:")
        for tid, traj, gt in failure_tasks:
            print(f"  {tid}  error_type={gt.get('error_type','')}  traj={traj.name}")
        return

    print("[prepare] 初始化 CriticalAgent...")
    ca = _build_critical_agent(config)

    records: list[dict] = []
    total = len(success_tasks) + len(failure_tasks)
    idx = 0

    # 成功 case
    print(f"\n[成功 case] n={len(success_tasks)}")
    for tid, traj, _ in success_tasks:
        idx += 1
        print(f"  [{idx}/{total}] {tid}", end="  ", flush=True)
        t0 = time.time()
        rec = run_single(tid, traj, ca, split="success", gt={})
        elapsed = round(time.time() - t0, 1)
        if rec:
            records.append(rec)
            print(f"ok ({elapsed}s)  step={rec['analysis']['predicted_step_id'] or 'null'}", flush=True)
        else:
            print("skipped", flush=True)

    # 失败 case
    print(f"\n[失败 case] n={len(failure_tasks)}")
    for tid, traj, gt in failure_tasks:
        idx += 1
        print(f"  [{idx}/{total}] {tid}", end="  ", flush=True)
        t0 = time.time()
        rec = run_single(tid, traj, ca, split="failure", gt=gt)
        elapsed = round(time.time() - t0, 1)
        if rec:
            records.append(rec)
            step_ok = rec["analysis"]["predicted_step_id"] == gt.get("error_step_id")
            print(f"ok ({elapsed}s)  step_ok={step_ok}", flush=True)
        else:
            print("skipped", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\n[output] {out_path}  ({len(records)} records)")


if __name__ == "__main__":
    main()
