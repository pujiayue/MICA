"""
review_trajectory.py — 人工验证辅助工具

将轨迹文件 + CA 分析结果渲染成可读的 Markdown 报告，
方便人工做 4.3.1d（定位准确性）和 4.3.2d（MI质量打分）验证。

用法：
  # 查看单条轨迹（含 CA 分析和 judge 结果）
  python scripts/review_trajectory.py --task django__django-11910

  # 批量生成所有 mi_quality_input 的阅读报告到 /tmp/review/
  python scripts/review_trajectory.py --all --output-dir /tmp/review

  # 交互式逐条浏览（按 Enter 下一条）
  python scripts/review_trajectory.py --all --interactive
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TRAJ_DIR   = PROJECT_ROOT / "data/trajectories/train"
INPUT_FILE = PROJECT_ROOT / "data/mi_quality_input.json"
JUDGE_FILE = PROJECT_ROOT / "data/mi_quality_results.json"


# ---------------------------------------------------------------------------
# 渲染 helpers
# ---------------------------------------------------------------------------

ACTION_TYPE_EMOJI = {
    "file_editor": "📝",
    "terminal":    "💻",
    "think":       "🧠",
    "task_tracker":"📋",
}

def _short(text: str, n: int = 400) -> str:
    text = (text or "").strip()
    return text[:n] + ("…" if len(text) > n else "")

def _render_step(s) -> str:
    emoji = ACTION_TYPE_EMOJI.get(s.action_type, "⚙️")
    lines = [f"  {emoji} Step {s.step_index} [{s.action_type}]"]

    content = (s.action_content or "").strip()
    # 提取 JSON command 里的关键字段让输出更可读
    try:
        d = json.loads(content.split(":", 1)[1]) if ":" in content else {}
        cmd = d.get("command", "")
        path = d.get("path", "")
        insert = d.get("insert_line", "")
        old_str = _short(d.get("old_str", ""), 120)
        new_str = _short(d.get("new_str", ""), 120)
        thought = _short(d.get("thought", ""), 200)
        if cmd == "str_replace":
            lines.append(f"     edit {path}")
            lines.append(f"     - {old_str}")
            lines.append(f"     + {new_str}")
        elif cmd in ("view", "create", "insert"):
            lines.append(f"     {cmd} {path}" + (f" line={insert}" if insert else ""))
        elif thought:
            lines.append(f"     {thought}")
        else:
            lines.append(f"     {_short(content, 250)}")
    except Exception:
        lines.append(f"     {_short(content, 250)}")

    obs = (s.observation or "").strip()
    if obs:
        lines.append(f"     → {_short(obs, 150)}")
    return "\n".join(lines)


def render_report(record: dict, judge_map: dict, traj_dir: Path) -> str:
    """生成单条记录的可读报告。"""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder

    task_id  = record["task_id"]
    split    = record["split"]
    analysis = record["analysis"]
    feedback = record.get("feedback", "")
    gt       = record.get("ground_truth", {})
    judge    = judge_map.get(task_id, {})

    lines = []
    sep = "=" * 70

    # ── 标题 ──
    lines += [sep, f"  {task_id}  [{split.upper()}]", sep]

    # ── 任务描述 ──
    candidates = list(traj_dir.glob(f"{task_id}_*.jsonl"))
    traj_path = candidates[0] if candidates else None
    if traj_path:
        try:
            meta, steps = TrajectoryRecorder.load(traj_path)
            desc = (meta.task_description or "").strip()
            # 提取 Problem 段落
            if "## Problem" in desc:
                prob = desc.split("## Problem", 1)[1].split("##")[0].strip()
            else:
                prob = desc[:500]
            lines += ["", "【任务描述（Bug 简介）】", _short(prob, 600), ""]
        except Exception as e:
            lines += [f"  ⚠️ 轨迹加载失败: {e}", ""]
            steps = []
    else:
        lines += ["  ⚠️ 轨迹文件未找到", ""]
        steps = []

    # ── 完整轨迹 ──
    if steps:
        lines += [f"【完整轨迹（共 {len(steps)} 步）】"]
        for s in steps:
            lines.append(_render_step(s))
        lines.append("")

    # ── CA 分析结果 ──
    lines += ["【CA 分析结果】"]
    pred_step = analysis.get("predicted_step_id") or "(无)"
    lines += [
        f"  定位步骤 ID : {pred_step}",
        f"  错误类型   : {analysis.get('predicted_error_type') or '(无)'}",
        f"  mistake_reason:",
        f"    {_short(analysis.get('tracer_mistake_reason') or '(无)', 500)}",
        "",
        "  CA 反馈（发给 Act Agent）:",
        f"    {_short(feedback, 600)}",
        "",
    ]

    # ── Ground Truth ──
    gt_step = gt.get("error_step_id") or "(无标注)"
    gt_type = gt.get("error_type")    or "(无标注)"
    step_match = "✅ 匹配" if (pred_step == gt_step and gt_step != "(无标注)") else \
                 ("⬛ 无GT" if gt_step == "(无标注)" else "❌ 不匹配")
    lines += [
        "【Ground Truth】",
        f"  GT 步骤 ID  : {gt_step}   {step_match}",
        f"  GT 错误类型 : {gt_type}",
        "",
    ]

    # ── 找到预测步和 GT 步的具体内容 ──
    if steps and gt_step != "(无标注)":
        pred_s = next((s for s in steps if s.step_id == pred_step), None)
        gt_s   = next((s for s in steps if s.step_id == gt_step),   None)
        if pred_s and pred_s != gt_s:
            lines += ["【预测步 vs GT步 对比】"]
            lines += [f"  >> 预测步 (step {pred_s.step_index}):"]
            lines.append(_render_step(pred_s))
            if gt_s:
                lines += [f"  >> GT步 (step {gt_s.step_index}):"]
                lines.append(_render_step(gt_s))
            lines.append("")
        elif pred_s and pred_s == gt_s:
            lines += [f"【预测步 = GT步（step {pred_s.step_index}）✅】"]
            lines.append(_render_step(pred_s))
            lines.append("")

    # ── LLM judge 分数 ──
    if judge and judge.get("score_by_dimension"):
        sd = judge["score_by_dimension"]
        total = judge.get("total_score", 0)
        lines += [
            "【LLM Judge 评分（供参考，你来打分时忽略此项）】",
            f"  总分: {total:.1f}/100",
            f"  loc={sd.get('localization_accuracy',0):.1f}  "
            f"err={sd.get('error_type_correctness',0):.1f}  "
            f"mi={sd.get('mi_explanation_credibility',0):.1f}  "
            f"fb={sd.get('feedback_actionability',0):.1f}",
        ]
        reasoning = (judge.get("reasoning") or "").strip()
        if reasoning:
            lines += [f"  reasoning: {_short(reasoning, 400)}"]
        lines.append("")

    # ── 人工打分表 ──
    lines += [
        "【你的打分（0=错 / 0.5=部分对 / 1=正确）】",
        "  localization_accuracy    (定位步骤是否准确):      ___",
        "  error_type_correctness   (错误类型分类是否准确):  ___",
        "  mi_explanation_credibility (MI解释是否有证据支撑): ___",
        "  feedback_actionability   (反馈是否有具体可执行动作): ___",
        "  备注: ___",
        "",
        sep,
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def load_judge_map(judge_file: Path) -> dict:
    if not judge_file.exists():
        return {}
    data = json.load(open(judge_file))
    results = data.get("results", []) if isinstance(data, dict) else data
    return {r["task_id"]: r for r in results if isinstance(r, dict)}


def main():
    p = argparse.ArgumentParser(description="人工验证轨迹阅读器")
    p.add_argument("--task",        help="单个 task_id")
    p.add_argument("--all",         action="store_true", help="处理所有 mi_quality_input 中的记录")
    p.add_argument("--interactive", action="store_true", help="交互式逐条浏览")
    p.add_argument("--output-dir",  default="/tmp/review", help="批量输出目录")
    p.add_argument("--input",       default=str(INPUT_FILE))
    p.add_argument("--judge",       default=str(JUDGE_FILE))
    p.add_argument("--traj-dir",    default=str(TRAJ_DIR))
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[error] input file not found: {input_path}")
        sys.exit(1)

    records: list[dict] = json.load(open(input_path))
    judge_map = load_judge_map(Path(args.judge))
    traj_dir  = Path(args.traj_dir)

    if args.task:
        rec = next((r for r in records if r["task_id"] == args.task), None)
        if not rec:
            print(f"[error] task {args.task!r} not found in {input_path}")
            sys.exit(1)
        print(render_report(rec, judge_map, traj_dir))
        return

    if args.all or args.interactive:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 去重（task_id 可能出现两次：success + failure）
        seen: set[str] = set()
        unique: list[dict] = []
        for r in records:
            key = f"{r['task_id']}_{r['split']}"
            if key not in seen:
                seen.add(key)
                unique.append(r)

        print(f"[review] {len(unique)} 条记录，输出到 {out_dir}/")
        for i, rec in enumerate(unique, 1):
            report = render_report(rec, judge_map, traj_dir)
            fname = out_dir / f"{i:02d}_{rec['task_id']}_{rec['split']}.txt"
            fname.write_text(report, encoding="utf-8")
            print(f"  [{i}/{len(unique)}] {fname.name}")

            if args.interactive:
                print(report)
                if i < len(unique):
                    try:
                        input("\n>>> 按 Enter 继续下一条，Ctrl+C 退出...")
                    except (KeyboardInterrupt, EOFError):
                        print("\n[中断]")
                        break
        print(f"\n[done] 报告已写入 {out_dir}/")
        return

    p.print_help()


if __name__ == "__main__":
    main()
