"""
run_tracerv2_ablation.py — TODO 3.2：TracerV2 vs 关键词启发式定位 ablation

目标：对比 TracerV2 LLM 归因 vs 旧 _preliminary_locate 关键词启发式
     对 CA→Act 反馈质量的影响。

实验设计：
  - 使用 E36 的前 20 个失败任务轨迹（已标注 error_step_id）
  - 条件 A（tracerv2=ON）：CriticalAgent 使用 TracerV2Locator 归因
  - 条件 B（tracerv2=OFF）：CriticalAgent 使用关键词启发式（_preliminary_locate）
  - 评估指标：
      1. mistake_reason 质量（包含步骤号/文件路径/函数名的比例）
      2. feedback 可操作性（"At step N, ... edit FILE ..." 格式命中率）
      3. 定位准确率（predicted_step vs ground_truth_step）
  - 输出：对比表 + JSON 结果文件

依赖条件：
  - vLLM 在 localhost:8000 运行
  - data/labeled/train_labeled.jsonl 存在（E36 训练集标注）
  - data/trajectories/train/ 存在（失败轨迹）

用法：
  python scripts/run_tracerv2_ablation.py --n 20
  python scripts/run_tracerv2_ablation.py --n 5  # 快速冒烟测试
  python scripts/run_tracerv2_ablation.py --dry-run  # 只打印任务列表不运行
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ---------------------------------------------------------------------------
# Feedback 质量评估 helpers
# ---------------------------------------------------------------------------

def _score_mistake_reason(reason: str) -> dict:
    """对 mistake_reason 文本打分（0/1 检测指标）。"""
    r = reason.lower()
    return {
        "has_step_number": bool(re.search(r"step\s*\d+", r)),
        "has_file_path": bool(re.search(r"\w+\.\w+|/\w+", reason)),
        "has_function_name": bool(re.search(r"\w+\(\)|def \w+|function\s+\w+", r)),
        "has_specific_action": bool(re.search(
            r"should (have |)edit|should (have |)modify|should (have |)fix|"
            r"instead of|rather than|correct approach", r
        )),
        "is_heuristic_placeholder": "[keyword heuristic]" in reason,
        "length": len(reason),
    }


def _score_feedback(feedback: str) -> dict:
    """对 CA 生成的 feedback 文本打分。"""
    f = feedback.lower()
    return {
        "has_at_step_format": bool(re.search(r"at step\s*\d+", f)),
        "has_instead_of": "instead of" in f,
        "has_file_reference": bool(re.search(r"\w+\.py|\w+/\w+\.\w+", feedback)),
        "has_edit_action": bool(re.search(
            r"\bedit\b|\bmodify\b|\bchange\b|\badd\b|\bremove\b|\bfix\b", f
        )),
        "has_because": "because" in f,
        "operationalizability_score": 0,  # 计算后填入
        "length": len(feedback),
        "is_thinking_leak": (
            feedback.strip().startswith(("The user", "I need to", "I should",
                                          "Let me", "We need to", "The task"))
        ),
    }


def _compute_operationalizability(fb_score: dict) -> float:
    """计算 feedback 可操作性综合分（0-1）。"""
    weights = {
        "has_at_step_format": 0.25,
        "has_instead_of":     0.20,
        "has_file_reference": 0.20,
        "has_edit_action":    0.20,
        "has_because":        0.15,
    }
    score = sum(weights[k] for k in weights if fb_score.get(k, False))
    # thinking 泄漏扣分
    if fb_score.get("is_thinking_leak"):
        score *= 0.2
    return round(score, 3)


# ---------------------------------------------------------------------------
# 主逻辑
# ---------------------------------------------------------------------------

def load_labeled_tasks(label_path: Path, n: int, start: int = 0):
    """从 train_labeled.jsonl 加载 n 个失败任务（有 ground_truth error_step_id）。"""
    tasks = []
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error_step_id"):
                tasks.append(obj)
    return tasks[start: start + n]


def _build_critical_agent(cfg: dict):
    """构造 CriticalAgent 及其所需的 4 个依赖（ablation 用最小配置）。"""
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory

    probe_registry = ProbeToolRegistry()
    skill_manager = SkillManager(
        skills_dir=cfg.get("skills_root_dir", "data/skills")
    )
    knowledge_base = MIKnowledgeBase(
        root_dir=cfg.get("knowledge_base", {}).get("root_dir", "knowledge_base")
        if isinstance(cfg.get("knowledge_base"), dict) else "knowledge_base"
    )
    contrastive_memory = ContrastiveMemory(
        memory_dir=cfg.get("contrastive_memory_dir", "data/contrastive_memory")
    )
    return CriticalAgent(cfg, probe_registry, skill_manager, knowledge_base, contrastive_memory)


def run_ca_analysis(
    task: dict,
    config: dict,
    use_tracerv2: bool,
    traj_dir: Path,
) -> dict | None:
    """对单个任务运行 CA 分析（不重执行 Act Agent），返回 feedback 文本和质量指标。"""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    raw_path = task.get("trajectory_path", "")
    traj_path = Path(raw_path) if raw_path else Path("__nonexistent__")
    if not traj_path.is_file():
        # fallback: 按 task_id 前缀搜索 traj_dir
        candidates = list(traj_dir.glob(f"{task['task_id']}_*.jsonl"))
        if not candidates:
            print(f"  [skip] {task['task_id']}: trajectory not found")
            return None
        traj_path = candidates[0]

    try:
        meta, steps = TrajectoryRecorder.load(traj_path)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: load error: {e}")
        return None

    cfg = {**config, "use_tracerv2": use_tracerv2}
    try:
        ca = _build_critical_agent(cfg)
    except Exception as e:
        print(f"  [skip] {task['task_id']}: CriticalAgent init error: {e}")
        return None

    t0 = time.time()
    try:
        analysis = ca.analyze(str(traj_path))
    except Exception as e:
        print(f"  [error] {task['task_id']}: analyze error: {e}")
        return None

    elapsed = time.time() - t0

    # 获取 CA 生成的 feedback
    try:
        feedback = ca.generate_act_feedback(str(traj_path), analysis)
    except Exception as e:
        feedback = f"[feedback generation error: {e}]"

    mistake_reason = analysis.tracer_mistake_reason or ""
    mr_score = _score_mistake_reason(mistake_reason)
    fb_score = _score_feedback(feedback)
    fb_score["operationalizability_score"] = _compute_operationalizability(fb_score)

    # 定位准确率（predicted_step vs ground_truth）
    predicted_step = analysis.predicted_step_id or ""
    gt_step = task.get("error_step_id", "")
    step_correct = (predicted_step == gt_step) if (predicted_step and gt_step) else None

    return {
        "task_id": task["task_id"],
        "use_tracerv2": use_tracerv2,
        "mistake_reason": mistake_reason[:300],
        "feedback_snippet": feedback[:300],
        "mistake_reason_score": mr_score,
        "feedback_score": fb_score,
        "predicted_step_id": predicted_step,
        "ground_truth_step_id": gt_step,
        "step_correct": step_correct,
        "elapsed_s": round(elapsed, 1),
    }


def print_comparison(tracerv2_results: list[dict], heuristic_results: list[dict]) -> None:
    """打印两组结果的对比表。"""
    def avg(results, key, subkey=None):
        vals = []
        for r in results:
            if subkey:
                v = r.get(key, {}).get(subkey, None)
            else:
                v = r.get(key, None)
            if v is not None:
                vals.append(float(v))
        return round(sum(vals) / len(vals), 3) if vals else None

    def pct(results, key, subkey=None):
        vals = []
        for r in results:
            if subkey:
                v = r.get(key, {}).get(subkey, None)
            else:
                v = r.get(key, None)
            if isinstance(v, bool):
                vals.append(1 if v else 0)
        return round(sum(vals) / len(vals) * 100, 1) if vals else None

    n = len(tracerv2_results)
    print(f"\n{'='*70}")
    print(f"TracerV2 vs 关键词启发式 Ablation 结果  (n={n} tasks each)")
    print(f"{'='*70}")
    print(f"{'指标':<40} {'TracerV2':>12} {'关键词':>12}")
    print(f"{'-'*70}")

    metrics = [
        ("feedback 可操作性分（0-1）",   "feedback_score",        "operationalizability_score"),
        ("feedback: At step N 格式 %",   "feedback_score",        "has_at_step_format"),
        ("feedback: 包含文件引用 %",      "feedback_score",        "has_file_reference"),
        ("feedback: 包含 instead of %",  "feedback_score",        "has_instead_of"),
        ("feedback: thinking 泄漏 %",    "feedback_score",        "is_thinking_leak"),
        ("mistake_reason: 含步骤号 %",   "mistake_reason_score",  "has_step_number"),
        ("mistake_reason: 含文件路径 %", "mistake_reason_score",  "has_file_path"),
        ("mistake_reason: 含函数名 %",   "mistake_reason_score",  "has_function_name"),
        ("定位步骤准确率 %",             None,                    None),
        ("平均耗时 (s)",                 None,                    None),
    ]

    for label, key, subkey in metrics:
        if label.startswith("平均耗时"):
            tv2_v = avg(tracerv2_results, "elapsed_s")
            heu_v = avg(heuristic_results, "elapsed_s")
            print(f"  {label:<38} {str(tv2_v):>12} {str(heu_v):>12}")
        elif label.startswith("定位"):
            tv2_v = pct(tracerv2_results, "step_correct")
            heu_v = pct(heuristic_results, "step_correct")
            print(f"  {label:<38} {str(tv2_v)+'%':>12} {str(heu_v)+'%':>12}")
        elif "score" in label or "分" in label:
            tv2_v = avg(tracerv2_results, key, subkey)
            heu_v = avg(heuristic_results, key, subkey)
            print(f"  {label:<38} {str(tv2_v):>12} {str(heu_v):>12}")
        else:
            tv2_v = pct(tracerv2_results, key, subkey)
            heu_v = pct(heuristic_results, key, subkey)
            tv2_str = f"{tv2_v}%" if tv2_v is not None else "N/A"
            heu_str = f"{heu_v}%" if heu_v is not None else "N/A"
            print(f"  {label:<38} {tv2_str:>12} {heu_str:>12}")

    print(f"{'='*70}")


def main() -> None:
    p = argparse.ArgumentParser(description="TracerV2 vs keyword heuristic ablation")
    p.add_argument("--n", type=int, default=20, help="Number of tasks (default: 20)")
    p.add_argument("--start", type=int, default=0, help="Start offset in label file")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--label-path", default="data/labeled/train_labeled.jsonl")
    p.add_argument("--traj-dir", default="data/trajectories/train")
    p.add_argument("--dry-run", action="store_true", help="Print task list only")
    p.add_argument("--tracerv2-only", action="store_true", help="Run only TracerV2 condition")
    p.add_argument("--heuristic-only", action="store_true", help="Run only heuristic condition")
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    config = {**cfg.get("llm", {}).get("critical_agent", {}), **cfg}
    config.pop("llm", None)

    label_path = Path(args.label_path)
    if not label_path.exists():
        print(f"[error] label file not found: {label_path}")
        sys.exit(1)

    tasks = load_labeled_tasks(label_path, args.n, args.start)
    print(f"[ablation] Loaded {len(tasks)} labeled failed tasks")

    if args.dry_run:
        for t in tasks:
            print(f"  {t['task_id']}  error_type={t.get('error_type')}  "
                  f"step_id={t.get('error_step_id', '')[:8]}")
        return

    traj_dir = Path(args.traj_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "data/evaluation" / f"tracerv2_ablation_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tracerv2_results: list[dict] = []
    heuristic_results: list[dict] = []

    # 条件 A: TracerV2
    if not args.heuristic_only:
        print(f"\n[条件 A] TracerV2 ON (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_ca_analysis(task, config, use_tracerv2=True, traj_dir=traj_dir)
            if r:
                tracerv2_results.append(r)
                ops = r["feedback_score"]["operationalizability_score"]
                print(f"ops={ops:.2f}  step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 条件 B: 关键词启发式
    if not args.tracerv2_only:
        print(f"\n[条件 B] 关键词启发式 OFF (n={len(tasks)})")
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['task_id']}", end="  ", flush=True)
            r = run_ca_analysis(task, config, use_tracerv2=False, traj_dir=traj_dir)
            if r:
                heuristic_results.append(r)
                ops = r["feedback_score"]["operationalizability_score"]
                print(f"ops={ops:.2f}  step_ok={r['step_correct']}", flush=True)
            else:
                print("skipped", flush=True)

    # 对比汇总
    if tracerv2_results and heuristic_results:
        print_comparison(tracerv2_results, heuristic_results)

    # 保存结果
    result_file = out_dir / "ablation_results.json"
    with open(result_file, "w") as f:
        json.dump({
            "generated_at": ts,
            "n_tasks": len(tasks),
            "tracerv2": tracerv2_results,
            "heuristic": heuristic_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n[output] {result_file}")


if __name__ == "__main__":
    main()
