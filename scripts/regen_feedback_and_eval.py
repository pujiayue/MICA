"""
regen_feedback_and_eval.py — 用修复后的 CA 重新生成 feedback，再用 LLM judge 对比打分

步骤：
  1. 加载 data/mi_quality_input.json (18 条)
  2. 对每条记录，用修复后的 CriticalAgent.generate_act_feedback() 生成新 feedback
     （CA model = aigcbest GPT-5.5 或 --local-model 使用本地 vLLM）
  3. 用 eval_mi_quality 的 score_record() 分别给旧/新 feedback 打分（judge 同上）
  4. 打印对比表，保存到 data/evaluation/regen_feedback_eval_<ts>.json

用法：
  # 外部 API（aigcbest）
  all_proxy= ALL_PROXY= python scripts/regen_feedback_and_eval.py

  # 本地 vLLM（如果恢复在线）
  python scripts/regen_feedback_and_eval.py --local-model Qwen3.6-35B-A3B

  # 只跑前 5 条调试
  all_proxy= ALL_PROXY= python scripts/regen_feedback_and_eval.py --n 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 清理代理
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# ---------------------------------------------------------------------------
# 外部 / 本地 API 选项
# ---------------------------------------------------------------------------

EXTERNAL_BASE_URL = os.environ.get("MICA_JUDGE_BASE_URL", "https://api.openai.com/v1")
EXTERNAL_API_KEY = os.environ.get("MICA_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
EXTERNAL_MODEL    = "gpt-4.1-mini"   # mini 限流更宽松

LOCAL_BASE_URL  = "http://localhost:8000/v1"
LOCAL_API_KEY   = "token-mica"


def _make_client(base_url: str, api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url)


# ---------------------------------------------------------------------------
# 构建轻量 CriticalAgent（只需要 generate_act_feedback）
# ---------------------------------------------------------------------------

def _build_ca(base_url: str, api_key: str, model: str):
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory

    cfg = {
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "max_tokens": 2048,
        "temperature": 0.0,
        "use_tracerv2": False,   # 不需要 tracerv2 定位，直接用现有 analysis
    }
    return CriticalAgent(
        cfg,
        ProbeToolRegistry(),
        SkillManager(skills_dir="data/skills"),
        MIKnowledgeBase(root_dir="knowledge_base"),
        ContrastiveMemory(memory_dir="data/contrastive_memory"),
        # enable_thinking=True → _thinking_extra={} → 不传 extra_body
        # 外部 API（aigcbest/OpenAI）不支持 vLLM 的 chat_template_kwargs，
        # 必须用 True 避免 "account_deactivated" 429 报错
        enable_thinking=True,
    )


# ---------------------------------------------------------------------------
# 把 mi_quality_input 的 analysis dict → AnalysisResult
# ---------------------------------------------------------------------------

def _make_analysis_result(record: dict) -> "AnalysisResult":
    from mica.critical_agent.critical_agent import AnalysisResult
    analysis = record.get("analysis", {})
    gt       = record.get("ground_truth", {})
    return AnalysisResult(
        trajectory_id=record["task_id"],
        error_step_id=analysis.get("predicted_step_id") or gt.get("error_step_id") or "",
        predicted_step_id=analysis.get("predicted_step_id"),
        predicted_error_type=analysis.get("predicted_error_type"),
        mechanism_explanation=analysis.get("tracer_mistake_reason") or "",
        quantitative_evidence=[],
        confidence=0.0,
        skill_used=None,
        skill_decision=None,
        tracer_mistake_reason=analysis.get("tracer_mistake_reason"),
    )


# ---------------------------------------------------------------------------
# 打印对比表
# ---------------------------------------------------------------------------

DIMS = [
    ("localization_accuracy",     "loc",  30),
    ("error_type_correctness",    "err",  20),
    ("mi_explanation_credibility","mi",   25),
    ("feedback_actionability",    "fb",   25),
]


def _print_comparison(old_results: list[dict], new_results: list[dict]) -> None:
    print(f"\n{'='*80}")
    print(f"{'task_id':<30} {'old_total':>9} {'new_total':>9} {'Δtotal':>8}  "
          f"{'old_fb':>7} {'new_fb':>7} {'Δfb':>6}")
    print(f"{'-'*80}")

    old_map = {r["task_id"]: r for r in old_results}
    new_map = {r["task_id"]: r for r in new_results}
    all_ids = list({**old_map, **new_map}.keys())

    delta_totals = []
    delta_fbs    = []
    for tid in all_ids:
        o = old_map.get(tid)
        n = new_map.get(tid)
        if not o or not n:
            continue
        if o.get("score_by_dimension") is None or n.get("score_by_dimension") is None:
            print(f"  {tid:<28}  {'ERR':>9}  {'ERR':>9}")
            continue
        ot  = o["total_score"]; nt = n["total_score"]
        ofb = o["score_by_dimension"].get("feedback_actionability", 0)
        nfb = n["score_by_dimension"].get("feedback_actionability", 0)
        dt  = nt - ot
        dfb = nfb - ofb
        delta_totals.append(dt)
        delta_fbs.append(dfb)
        flag = "✅" if dfb > 0 else ("➖" if dfb == 0 else "❌")
        print(f"  {tid:<28} {ot:>9.1f} {nt:>9.1f} {dt:>+8.1f}  "
              f"{ofb:>7.2f} {nfb:>7.2f} {dfb:>+6.2f} {flag}")

    print(f"{'-'*80}")
    n_ok = len(delta_totals)
    if n_ok:
        avg_dt  = sum(delta_totals) / n_ok
        avg_dfb = sum(delta_fbs)    / n_ok
        print(f"  {'AVERAGE':<28} {'':>9} {'':>9} {avg_dt:>+8.1f}  "
              f"{'':>7} {'':>7} {avg_dfb:>+6.2f}")
    print(f"{'='*80}\n")


def _dim_avg(results: list[dict], dim: str) -> float:
    valid = [r for r in results if r.get("score_by_dimension")]
    if not valid:
        return 0.0
    vals = [r["score_by_dimension"].get(dim, 0) for r in valid]
    return sum(vals) / len(vals)


def _total_avg(results: list[dict]) -> float:
    valid = [r for r in results if r.get("total_score") is not None]
    if not valid:
        return 0.0
    return sum(r["total_score"] for r in valid) / len(valid)


def _print_dim_summary(old_results, new_results):
    print(f"\n{'维度平均分对比':^60}")
    print(f"{'维度':<35} {'旧版':>8} {'新版':>8} {'Δ':>8}")
    print(f"{'-'*60}")
    for dim, short, _ in DIMS:
        ov = _dim_avg(old_results, dim) * 100
        nv = _dim_avg(new_results, dim) * 100
        print(f"  {dim:<33} {ov:>8.1f} {nv:>8.1f} {nv-ov:>+8.1f}")
    print(f"{'-'*60}")
    ot = _total_avg(old_results)
    nt = _total_avg(new_results)
    print(f"  {'总分 (0-100)':<33} {ot:>8.1f} {nt:>8.1f} {nt-ot:>+8.1f}")
    print()


# ---------------------------------------------------------------------------
# judge 打分（复用 eval_mi_quality 逻辑）
# ---------------------------------------------------------------------------

def _judge_record(record: dict, client, model: str, system_prompt: str) -> dict:
    from scripts.eval_mi_quality import score_record
    for attempt in range(4):
        result = score_record(record, client, model, system_prompt)
        if result.get("error") and "429" in str(result.get("error", "")):
            wait = 20 * (attempt + 1)
            print(f"\n    [429 rate-limit, wait {wait}s]", end="  ", flush=True)
            time.sleep(wait)
            continue
        return result
    return result


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="CA 修复后 feedback 对比评估")
    p.add_argument("--input", default="data/mi_quality_input.json")
    p.add_argument("--traj-dir", default="data/trajectories/train")
    p.add_argument("--n", type=int, default=None, help="只跑前 n 条（调试用）")
    p.add_argument("--local-model", default=None, help="使用本地 vLLM 模型名（否则用外部 API）")
    p.add_argument("--ca-model", default=None,
                   help="CA 用的模型名（不指定则与 judge 模型相同）")
    p.add_argument("--judge-model", default=EXTERNAL_MODEL,
                   help=f"judge 模型名（默认 {EXTERNAL_MODEL}）")
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    # 确定 base_url / api_key / model
    if args.local_model:
        base_url = LOCAL_BASE_URL
        api_key  = LOCAL_API_KEY
        judge_model = args.local_model
        ca_model    = args.ca_model or args.local_model
    else:
        base_url = EXTERNAL_BASE_URL
        api_key  = EXTERNAL_API_KEY
        if not api_key:
            p.error("Set MICA_JUDGE_API_KEY or OPENAI_API_KEY for external evaluation")
        judge_model = args.judge_model
        ca_model    = args.ca_model or judge_model

    print(f"[regen_feedback] CA model    : {ca_model} @ {base_url}")
    print(f"[regen_feedback] Judge model : {judge_model} @ {base_url}")

    # 加载数据
    input_path = Path(args.input)
    records: list[dict] = json.load(open(input_path))
    if args.n:
        records = records[:args.n]
    print(f"[regen_feedback] {len(records)} records loaded")

    traj_dir = Path(args.traj_dir)

    # 构建 CA（只需 generate_act_feedback）
    ca = _build_ca(base_url, api_key, ca_model)

    # 构建 judge client
    judge_client = _make_client(base_url, api_key)
    from mica.evaluation.rubric import build_judge_system_prompt
    system_prompt = build_judge_system_prompt()

    # ---------------------------------------------------------------------------
    # Phase A: 用修复后 CA 重新生成 feedback
    # ---------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Phase A: 重新生成 feedback（修复后 CA）")
    print(f"{'='*60}")

    new_records: list[dict] = []
    for i, rec in enumerate(records, 1):
        tid = rec["task_id"]
        candidates = list(traj_dir.glob(f"{tid}_*.jsonl"))
        if not candidates:
            print(f"  [{i}/{len(records)}] {tid} — ⚠ 轨迹未找到，使用原 feedback")
            new_rec = deepcopy(rec)
            new_records.append(new_rec)
            continue

        traj_path = str(candidates[0])
        analysis  = _make_analysis_result(rec)
        print(f"  [{i}/{len(records)}] {tid}", end="  ", flush=True)
        t0 = time.time()
        new_fb = None
        for attempt in range(4):
            try:
                new_fb = ca.generate_act_feedback(traj_path, analysis)
                break
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg:
                    wait = 20 * (attempt + 1)
                    print(f"\n    [429 rate-limit attempt {attempt+1}, wait {wait}s]",
                          end="  ", flush=True)
                    time.sleep(wait)
                else:
                    elapsed = round(time.time() - t0, 1)
                    print(f"ERROR ({elapsed}s): {err_msg[:80]}")
                    new_fb = rec.get("feedback", "")
                    break
        if new_fb is None:
            new_fb = rec.get("feedback", "")
        elapsed = round(time.time() - t0, 1)
        print(f"ok ({elapsed}s)  len={len(new_fb)}")
        time.sleep(3)   # 避免连续 429

        new_rec = deepcopy(rec)
        new_rec["feedback"] = new_fb
        new_rec["new_feedback"] = new_fb
        new_rec["old_feedback"] = rec.get("feedback", "")
        new_records.append(new_rec)

    # ---------------------------------------------------------------------------
    # Phase B: 分别给旧/新 feedback 评分
    # ---------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Phase B: LLM judge 评分（旧 feedback）")
    print(f"{'='*60}")

    old_results: list[dict] = []
    for i, rec in enumerate(records, 1):
        tid = rec["task_id"]
        print(f"  [{i}/{len(records)}] {tid}", end="  ", flush=True)
        result = _judge_record(rec, judge_client, judge_model, system_prompt)
        old_results.append(result)
        if result.get("total_score") is not None:
            fb_sc = result["score_by_dimension"].get("feedback_actionability", 0)
            print(f"total={result['total_score']:.1f}  fb={fb_sc:.2f}")
        else:
            print(f"ERROR: {result.get('error','?')[:50]}")
        time.sleep(3)

    print(f"\n{'='*60}")
    print("Phase B: LLM judge 评分（新 feedback）")
    print(f"{'='*60}")

    new_results: list[dict] = []
    for i, rec in enumerate(new_records, 1):
        tid = rec["task_id"]
        print(f"  [{i}/{len(new_records)}] {tid}", end="  ", flush=True)
        result = _judge_record(rec, judge_client, judge_model, system_prompt)
        new_results.append(result)
        if result.get("total_score") is not None:
            fb_sc = result["score_by_dimension"].get("feedback_actionability", 0)
            print(f"total={result['total_score']:.1f}  fb={fb_sc:.2f}")
        else:
            print(f"ERROR: {result.get('error','?')[:50]}")
        time.sleep(3)

    # ---------------------------------------------------------------------------
    # 打印对比
    # ---------------------------------------------------------------------------
    print("\n【逐条对比：旧 feedback vs 新 feedback】")
    _print_comparison(old_results, new_results)
    _print_dim_summary(old_results, new_results)

    # 保存
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else \
              PROJECT_ROOT / f"data/evaluation/regen_feedback_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 新 feedback 样本
    samples = [
        {
            "task_id": nr["task_id"],
            "split":   nr.get("split"),
            "old_feedback": nr.get("old_feedback", ""),
            "new_feedback": nr.get("new_feedback", nr.get("feedback", "")),
        }
        for nr in new_records
    ]

    output = {
        "generated_at": datetime.now().isoformat(),
        "ca_model": ca_model,
        "judge_model": judge_model,
        "n_records": len(records),
        "summary": {
            "old": {
                "avg_total": _total_avg(old_results),
                "avg_dims": {d: _dim_avg(old_results, d) for d, *_ in DIMS},
            },
            "new": {
                "avg_total": _total_avg(new_results),
                "avg_dims": {d: _dim_avg(new_results, d) for d, *_ in DIMS},
            },
            "delta_total": _total_avg(new_results) - _total_avg(old_results),
            "delta_feedback_actionability": (
                _dim_avg(new_results, "feedback_actionability")
                - _dim_avg(old_results, "feedback_actionability")
            ),
        },
        "old_judge_results": old_results,
        "new_judge_results": new_results,
        "feedback_samples": samples,
    }
    out_file = out_dir / "comparison.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[output] {out_file}")


if __name__ == "__main__":
    main()
