"""
run_two_stage_mi_v1.py — TODO 4.5c：两阶段 MI 分析离线评估

在已有标注轨迹上运行 CriticalAgent.run_two_stage()，
对比两阶段解耦 vs 单阶段 analyze()（来自 mi_quality_input.json）的 MI feedback 质量。

输出：
  - data/evaluation/two_stage_mi_v1_<ts>/results.json  — 每条轨迹的两阶段分析结果
  - data/evaluation/two_stage_mi_v1_<ts>/comparison.json — 与 mi_quality_input 对比

用法：
  # 使用 TracerV2（需要 vLLM 在线）
  python scripts/run_two_stage_mi_v1.py --use-tracerv2

  # 使用关键词启发式（无需 vLLM，离线可用）
  python scripts/run_two_stage_mi_v1.py

  # 只跑 Phase1（定位，不跑 MI 精细分析）
  python scripts/run_two_stage_mi_v1.py --phase1-only

  # 限制条数（调试）
  python scripts/run_two_stage_mi_v1.py --n 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DEFAULT_INPUT  = "data/mi_quality_input.json"
DEFAULT_TRAJ_DIR = "data/trajectories/train"
DEFAULT_LABEL_PATH = "data/labeled/train_labeled.jsonl"


# ---------------------------------------------------------------------------
# CriticalAgent 构建
# ---------------------------------------------------------------------------

def _build_critical_agent(cfg: dict, use_tracerv2: bool):
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.probes.logits_probe import LogitsEntropyProbe
    from mica.probes.attention_probe import AttentionProbe
    from mica.probes.hidden_state_probe import HiddenStateProbe
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory

    cfg = dict(cfg)
    cfg["use_tracerv2"] = use_tracerv2

    # Register probes so MI Doc Library can actually call them
    _llm = cfg.get("llm", {}).get("act_agent", cfg.get("llm", {}))
    _probes_cfg = cfg.get("probes", {})
    _probe_config = {
        "base_url": _llm.get("base_url", "http://localhost:8000/v1") if isinstance(_llm, dict) else "http://localhost:8000/v1",
        "api_key":  _llm.get("api_key", "token-mica") if isinstance(_llm, dict) else "token-mica",
        "served_model_name": "Qwen3.6-35B-A3B",
        "attn_hook_server_url": _probes_cfg.get("attn_hook_server_url", ""),
        "hs_hook_server_url":   _probes_cfg.get("hs_hook_server_url", ""),
    }
    _hook_dir = "/new_disk1/jiayue_pu_data/code_ready/vLLM-Hook"
    _model_name = "Qwen3.6-35B-A3B"
    probes = ProbeToolRegistry()
    for ProbeClass in (LogitsEntropyProbe, AttentionProbe, HiddenStateProbe):
        try:
            probes.register(ProbeClass(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        except Exception:
            pass

    return CriticalAgent(
        cfg,
        probes,
        SkillManager(skills_dir=cfg.get("skills_root_dir", "data/skills")),
        MIKnowledgeBase(
            root_dir=(
                cfg.get("knowledge_base", {}).get("root_dir", "knowledge_base")
                if isinstance(cfg.get("knowledge_base"), dict) else "knowledge_base"
            )
        ),
        ContrastiveMemory(memory_dir=cfg.get("contrastive_memory_dir", "data/contrastive_memory")),
    )


# ---------------------------------------------------------------------------
# feedback 质量简单评分（不需要 LLM judge，基于启发式规则）
# ---------------------------------------------------------------------------

def _heuristic_score(feedback: str) -> dict[str, float]:
    """启发式评分：检查 feedback 中的关键质量信号。"""
    fb = feedback or ""
    return {
        "has_step_ref":    float("step" in fb.lower() or "at step" in fb.lower()),
        "has_file_ref":    float(any(x in fb for x in [".py", ".js", ".ts", ".java", ".c", ".cpp"])),
        "has_action_verb": float(any(w in fb.lower() for w in ["instead", "should", "fix", "add", "remove", "change", "edit", "replace"])),
        "length_ok":       float(len(fb) >= 100),
        "actionability":   0.0,  # 填充后赋值
    }


def _compute_actionability(scores: dict) -> float:
    w = {"has_step_ref": 0.3, "has_file_ref": 0.3, "has_action_verb": 0.2, "length_ok": 0.2}
    total = sum(scores[k] * v for k, v in w.items() if k in scores)
    scores["actionability"] = round(total, 3)
    return total


# ---------------------------------------------------------------------------
# 主逻辑
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="两阶段 MI 分析离线评估（4.5c）")
    p.add_argument("--input",        default=DEFAULT_INPUT, help="mi_quality_input.json 路径")
    p.add_argument("--traj-dir",     default=DEFAULT_TRAJ_DIR)
    p.add_argument("--config",       default="config.yaml")
    p.add_argument("--n",            type=int, default=None, help="最多处理 n 条记录")
    p.add_argument("--use-tracerv2",      action="store_true", help="Phase1 用 TracerV2（需 vLLM）")
    p.add_argument("--use-direct-llm-v2", action="store_true", help="Phase1 用 DirectLLM v2（root-cause 区分 + 3步CoT，52.6%准确率；需 vLLM）")
    p.add_argument("--phase1-only",       action="store_true", help="只跑 Phase1（定位），跳过 MI 精细分析")
    p.add_argument("--output-dir",   default=None)
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    # 加载输入
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[error] input not found: {input_path}")
        sys.exit(1)

    with open(input_path) as f:
        records: list[dict] = json.load(f)

    if args.n:
        records = records[:args.n]

    if args.use_direct_llm_v2 and args.use_tracerv2:
        print("[warn] --use-direct-llm-v2 and --use-tracerv2 both set; --use-direct-llm-v2 takes priority")

    print(f"[run_two_stage_mi_v1] Loaded {len(records)} records from {input_path}")
    _p1_label = (
        "DirectLLM v2 (vLLM required, 52.6% acc)" if args.use_direct_llm_v2
        else ("TracerV2 (vLLM required)" if args.use_tracerv2 else "keyword_heuristic (offline)")
    )
    print(f"  Phase1 method: {_p1_label}")
    print(f"  Phase2 MI: {'SKIP (phase1_only)' if args.phase1_only else 'MI Doc Library analysis'}")

    # 加载配置
    import yaml
    with open(args.config) as f:
        raw_cfg = yaml.safe_load(f)
    config = {**raw_cfg.get("llm", {}).get("critical_agent", {}), **raw_cfg}
    config.pop("llm", None)

    print("[run_two_stage_mi_v1] 初始化 CriticalAgent...")
    ca = _build_critical_agent(config, use_tracerv2=args.use_tracerv2 and not args.use_direct_llm_v2)

    # Build DirectLLMLocator if requested
    _direct_locator = None
    if args.use_direct_llm_v2:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from run_direct_llm_localization import DirectLLMLocator as _DirectLLMLocator
        _llm_cfg = raw_cfg.get("llm", {}).get("error_locator", raw_cfg.get("llm", {}).get("critical_agent", {}))
        _direct_locator = _DirectLLMLocator(
            config={
                "model": _llm_cfg.get("model", "Qwen3.6-35B-A3B"),
                "base_url": _llm_cfg.get("base_url", "http://localhost:8000/v1"),
                "api_key": _llm_cfg.get("api_key", "token-mica"),
            },
            prompt_version=2,
        )
        print("[run_two_stage_mi_v1] DirectLLMLocator v2 初始化完成")

    traj_dir = Path(args.traj_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else \
              PROJECT_ROOT / f"data/evaluation/two_stage_mi_v1_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    n_ok = 0
    n_err = 0

    for i, rec in enumerate(records, 1):
        task_id = rec.get("task_id", "(unknown)")
        split   = rec.get("split", "unknown")
        gt      = rec.get("ground_truth", {})
        old_analysis = rec.get("analysis", {})
        old_feedback = rec.get("feedback", "")

        # 找轨迹文件
        candidates = list(traj_dir.glob(f"{task_id}_*.jsonl"))
        traj_path = candidates[0] if candidates else None
        if not traj_path:
            print(f"  [{i}/{len(records)}] {task_id} — ⚠️ 轨迹未找到，跳过")
            n_err += 1
            results.append({"task_id": task_id, "split": split, "error": "trajectory_not_found"})
            continue

        print(f"  [{i}/{len(records)}] {task_id}", end="  ", flush=True)
        t0 = time.time()
        try:
            result = ca.run_two_stage(str(traj_path), phase1_only=args.phase1_only, locator=_direct_locator)
            elapsed = round(time.time() - t0, 1)

            p1 = result["phase1"]
            p2 = result.get("phase2") or {}

            # 评分：对比两阶段 feedback vs 旧 analyze() feedback
            new_feedback = p2.get("feedback", "") if p2 else ""
            new_scores   = _heuristic_score(new_feedback)
            _compute_actionability(new_scores)
            old_scores   = _heuristic_score(old_feedback)
            _compute_actionability(old_scores)

            # 定位准确率（与 GT 比较）
            gt_step = gt.get("error_step_id")
            pred_step = p1.get("predicted_step_id")
            step_match = (pred_step == gt_step) if gt_step else None

            row = {
                "task_id": task_id,
                "split": split,
                "phase1": p1,
                "phase2": p2 if p2 else None,
                "total_elapsed_s": result["total_elapsed_s"],
                "ground_truth_step": gt_step,
                "step_match": step_match,
                "new_feedback_scores": new_scores,
                "old_analysis_step": old_analysis.get("predicted_step_id"),
                "old_feedback_actionability": old_scores["actionability"],
            }
            results.append(row)
            n_ok += 1

            step_ok_str = ("✅" if step_match else "❌") if step_match is not None else "—"
            print(f"ok ({elapsed}s)  step={pred_step} {step_ok_str}  fb_score={new_scores['actionability']:.2f}")

        except Exception as e:
            elapsed = round(time.time() - t0, 1)
            print(f"ERROR ({elapsed}s): {str(e)[:80]}")
            n_err += 1
            results.append({"task_id": task_id, "split": split, "error": str(e)})

    # ── 汇总统计 ──
    valid = [r for r in results if "phase1" in r]
    n_fail_tasks = [r for r in valid if r["split"] == "failure"]
    step_matches  = [r for r in n_fail_tasks if r.get("step_match") is True]
    step_total    = [r for r in n_fail_tasks if r.get("step_match") is not None]

    localization_acc = len(step_matches) / len(step_total) if step_total else 0.0
    avg_new_fb  = sum(r["new_feedback_scores"]["actionability"] for r in valid if r.get("new_feedback_scores")) / max(len(valid), 1)
    avg_old_fb  = sum(r.get("old_feedback_actionability", 0) for r in valid) / max(len(valid), 1)

    # Phase2 MI 方法统计
    p2_valid = [r for r in valid if r.get("phase2")]
    mi_methods_counter: dict[str, int] = {}
    for r in p2_valid:
        for doc_id in (r["phase2"].get("mi_methods_selected") or []):
            mi_methods_counter[doc_id] = mi_methods_counter.get(doc_id, 0) + 1

    summary = {
        "n_total": len(records),
        "n_ok": n_ok,
        "n_err": n_err,
        "phase1_method": "direct_llm_v2" if args.use_direct_llm_v2 else ("tracerv2" if args.use_tracerv2 else "keyword_heuristic"),
        "phase2_enabled": not args.phase1_only,
        "localization_accuracy": round(localization_acc, 4),
        "n_step_compared": len(step_total),
        "n_step_match": len(step_matches),
        "avg_new_feedback_actionability": round(avg_new_fb, 4),
        "avg_old_feedback_actionability": round(avg_old_fb, 4),
        "feedback_delta": round(avg_new_fb - avg_old_fb, 4),
        "top_mi_methods": sorted(mi_methods_counter.items(), key=lambda x: -x[1])[:5],
    }

    print(f"\n{'='*65}")
    print(f"两阶段 MI 分析汇总  (n={n_ok}, failed={n_err})")
    print(f"{'='*65}")
    print(f"  Phase1 方法          : {summary['phase1_method']}")
    print(f"  定位准确率           : {localization_acc:.1%}  ({len(step_matches)}/{len(step_total)} failure tasks)")
    print(f"  新 feedback 可操作性 : {avg_new_fb:.3f}  (两阶段 feedback)")
    print(f"  旧 feedback 可操作性 : {avg_old_fb:.3f}  (analyze() feedback，来自 mi_quality_input)")
    print(f"  delta                : {avg_new_fb - avg_old_fb:+.3f}")
    if mi_methods_counter:
        print(f"  常用 MI 方法         : {summary['top_mi_methods']}")
    print(f"{'='*65}\n")

    # 保存
    out_results = out_dir / "results.json"
    out_summary = out_dir / "summary.json"
    with open(out_results, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "input_file": str(input_path),
            "phase1_method": summary["phase1_method"],
            "phase2_enabled": summary["phase2_enabled"],
            "summary": summary,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[output] {out_results}")
    print(f"[output] {out_summary}")


if __name__ == "__main__":
    main()
