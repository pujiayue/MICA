"""
eval_mi_quality.py — TODO 4.3.2b：LLM-as-Judge MI 解释质量评分脚本

功能：
  读取 CA 分析结果 JSON 文件，对每条记录调用 Qwen3.6 vLLM 按 Rubric 打分，
  输出每条记录的 {score_by_dimension, total_score, reasoning} 及汇总平均分。

输入 JSON 格式（list of records）：
  [
    {
      "task_id": "...",
      "analysis": {
        "predicted_step_id": "...",
        "predicted_error_type": "...",
        "tracer_mistake_reason": "...",
        "trajectory_snippet": "..."    // optional
      },
      "feedback": "...",
      "ground_truth": {
        "error_step_id": "...",
        "error_type": "..."
      }
    },
    ...
  ]

用法：
  python scripts/eval_mi_quality.py --input data/ca_results.json --n 20 --output data/mi_quality.json
  python scripts/eval_mi_quality.py --input data/ca_results.json --dry-run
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
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 代理清理：vLLM 跑在本机，不需要代理
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# vLLM 默认配置
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "Qwen3.6-35B-A3B"
DEFAULT_API_KEY = "token-mica"

# ---------------------------------------------------------------------------
# JSON 提取 helper（支持 Qwen3 thinking leak）
# ---------------------------------------------------------------------------


def _extract_json_after_think(raw: str) -> dict[str, Any]:
    """从 LLM 输出中提取 JSON，处理 <think>…</think> 思维块。"""
    # 去除 <think>…</think> 块（Qwen3 风格）
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # 去除 </think> 残留（没有开头的情况）
    raw = re.sub(r"</think>", "", raw).strip()
    # 去除 markdown 代码围栏
    raw = re.sub(r"```(?:json)?\s*([\s\S]*?)```", r"\1", raw).strip()
    # 直接解析
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # 提取第一个 {...} 块
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {}


# ---------------------------------------------------------------------------
# LLM-as-Judge 调用
# ---------------------------------------------------------------------------


def call_judge_llm(
    client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    use_vllm_thinking_off: bool = False,
) -> dict[str, Any]:
    """调用 judge LLM，返回解析后的 JSON dict。

    use_vllm_thinking_off=True 时传 vLLM 专用 extra_body 关闭 thinking；
    外部 API（aigcbest/OpenAI）设为 False（默认），否则会返回 429。
    """
    kwargs: dict = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if use_vllm_thinking_off:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    response = client.chat.completions.create(**kwargs)
    raw = response.choices[0].message.content or "{}"
    return _extract_json_after_think(raw)


# ---------------------------------------------------------------------------
# 单条记录评分
# ---------------------------------------------------------------------------


def score_record(
    record: dict[str, Any],
    client,
    model: str,
    system_prompt: str,
) -> dict[str, Any]:
    """
    对单条 CA 分析记录调用 LLM 打分。

    返回 dict 包含：
      task_id, score_by_dimension, total_score, reasoning,
      predicted_step_id, predicted_error_type,
      ground_truth_error_step, ground_truth_error_type,
      elapsed_s, error（如果失败）
    """
    from mica.evaluation.rubric import (
        DimensionScores,
        MIQualityScore,
        compute_total_score,
        build_judge_user_prompt,
    )

    task_id = record.get("task_id", "(unknown)")
    analysis = record.get("analysis", {})
    gt = record.get("ground_truth", {})

    predicted_step_id = analysis.get("predicted_step_id")
    predicted_error_type = analysis.get("predicted_error_type")
    tracer_mistake_reason = analysis.get("tracer_mistake_reason")
    trajectory_snippet = analysis.get("trajectory_snippet", "")
    feedback = record.get("feedback", "")
    ground_truth_error_step = gt.get("error_step_id")
    ground_truth_error_type = gt.get("error_type")

    user_prompt = build_judge_user_prompt(
        task_id=task_id,
        trajectory_snippet=trajectory_snippet,
        predicted_step_id=predicted_step_id,
        predicted_error_type=predicted_error_type,
        tracer_mistake_reason=tracer_mistake_reason,
        feedback=feedback,
        ground_truth_error_step=ground_truth_error_step,
        ground_truth_error_type=ground_truth_error_type,
    )

    t0 = time.time()
    try:
        data = call_judge_llm(client, model, system_prompt, user_prompt)
    except Exception as exc:
        elapsed = round(time.time() - t0, 1)
        return {
            "task_id": task_id,
            "score_by_dimension": None,
            "total_score": None,
            "reasoning": None,
            "error": str(exc),
            "elapsed_s": elapsed,
        }
    elapsed = round(time.time() - t0, 1)

    # 解析维度分数
    dim_scores = DimensionScores.from_dict(data)
    total = compute_total_score(dim_scores)
    reasoning = data.get("reasoning", "")

    quality_score = MIQualityScore(
        task_id=task_id,
        scores=dim_scores,
        total_score=total,
        reasoning=reasoning,
        predicted_step_id=predicted_step_id,
        predicted_error_type=predicted_error_type,
        ground_truth_error_step=ground_truth_error_step,
        ground_truth_error_type=ground_truth_error_type,
    )

    result = quality_score.to_dict()
    result["elapsed_s"] = elapsed
    return result


# ---------------------------------------------------------------------------
# 汇总统计
# ---------------------------------------------------------------------------


def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """计算所有成功记录的维度平均分和总分平均值。"""
    valid = [r for r in results if r.get("score_by_dimension") is not None]
    if not valid:
        return {"n_evaluated": 0, "n_failed": len(results)}

    dims = ["localization_accuracy", "error_type_correctness",
            "mi_explanation_credibility", "feedback_actionability"]

    dim_avgs: dict[str, float] = {}
    for dim in dims:
        vals = [r["score_by_dimension"][dim] for r in valid
                if r["score_by_dimension"].get(dim) is not None]
        dim_avgs[dim] = round(sum(vals) / len(vals), 4) if vals else 0.0

    total_vals = [r["total_score"] for r in valid if r.get("total_score") is not None]
    avg_total = round(sum(total_vals) / len(total_vals), 2) if total_vals else 0.0

    elapsed_vals = [r["elapsed_s"] for r in valid if r.get("elapsed_s") is not None]
    avg_elapsed = round(sum(elapsed_vals) / len(elapsed_vals), 1) if elapsed_vals else 0.0

    return {
        "n_evaluated": len(valid),
        "n_failed": len(results) - len(valid),
        "avg_total_score": avg_total,
        "avg_score_by_dimension": dim_avgs,
        "avg_elapsed_s": avg_elapsed,
    }


# ---------------------------------------------------------------------------
# 打印汇总表
# ---------------------------------------------------------------------------


def print_summary_table(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """打印汇总评分表。"""
    from mica.evaluation.rubric import DIMENSION_WEIGHTS

    n = summary["n_evaluated"]
    n_fail = summary["n_failed"]
    print(f"\n{'='*65}")
    print(f"MI 解释质量评分汇总  (evaluated={n}, failed={n_fail})")
    print(f"{'='*65}")
    print(f"{'维度':<32} {'权重':>6} {'平均分(0-1)':>12} {'加权分':>10}")
    print(f"{'-'*65}")

    dim_avgs = summary.get("avg_score_by_dimension", {})
    for dim, weight in DIMENSION_WEIGHTS.items():
        avg_raw = dim_avgs.get(dim, 0.0)
        weighted = round(avg_raw * weight, 2)
        print(f"  {dim:<30} {weight:>6} {avg_raw:>12.3f} {weighted:>10.2f}")

    print(f"{'-'*65}")
    print(f"  {'总分 (0–100)':<30} {'100':>6} {'':>12} {summary['avg_total_score']:>10.2f}")
    print(f"  {'平均耗时 (s)':<30} {'':>6} {'':>12} {summary['avg_elapsed_s']:>10.1f}")
    print(f"{'='*65}")

    # 显示各条记录摘要
    if results:
        print(f"\n{'task_id':<30} {'total':>7} {'loc':>6} {'err':>6} {'mi':>6} {'fb':>6}")
        print(f"{'-'*65}")
        for r in results:
            if r.get("score_by_dimension") is None:
                print(f"  {r['task_id']:<28} {'ERROR':>7}  [error: {r.get('error','?')[:30]}]")
                continue
            sc = r["score_by_dimension"]
            print(
                f"  {r['task_id']:<28} {r['total_score']:>7.1f}"
                f" {sc['localization_accuracy']:>6.1f}"
                f" {sc['error_type_correctness']:>6.1f}"
                f" {sc['mi_explanation_credibility']:>6.1f}"
                f" {sc['feedback_actionability']:>6.1f}"
            )
    print()


# ---------------------------------------------------------------------------
# 主逻辑
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(
        description="LLM-as-Judge: evaluate CriticalAgent MI analysis quality"
    )
    p.add_argument("--input", required=True, help="JSON 文件路径（CA 分析结果列表）")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"vLLM 模型名（默认 {DEFAULT_MODEL}）")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help=f"vLLM base URL（默认 {DEFAULT_BASE_URL}）")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key（默认 token-mica）")
    p.add_argument("--n", type=int, default=None, help="最多评估 n 条记录")
    p.add_argument("--output", default=None, help="输出 JSON 文件路径（不指定则自动生成）")
    p.add_argument("--dry-run", action="store_true", help="只打印记录列表，不调用 LLM")
    p.add_argument("--max-tokens", type=int, default=1024, help="LLM 最大输出 token 数")
    p.add_argument("--temperature", type=float, default=0.0, help="LLM 温度（默认 0）")
    args = p.parse_args()

    os.chdir(PROJECT_ROOT)

    # 加载输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[error] 输入文件不存在: {input_path}")
        sys.exit(1)

    with open(input_path, encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    if not isinstance(records, list):
        print("[error] 输入 JSON 应为 list of records")
        sys.exit(1)

    # 截取前 n 条
    if args.n is not None:
        records = records[: args.n]

    print(f"[eval_mi_quality] Loaded {len(records)} records from {input_path}")

    if args.dry_run:
        print("\n[dry-run] 记录列表：")
        for r in records:
            task_id = r.get("task_id", "(unknown)")
            gt = r.get("ground_truth", {})
            print(f"  {task_id}  gt_step={gt.get('error_step_id', '?')}  "
                  f"gt_type={gt.get('error_type', '?')}")
        return

    # 导入 Rubric 并构建 system prompt
    from mica.evaluation.rubric import build_judge_system_prompt
    system_prompt = build_judge_system_prompt()

    # 初始化 OpenAI-compatible client（指向本机 vLLM）
    try:
        from openai import OpenAI
    except ImportError:
        print("[error] openai 包未安装，请 pip install openai")
        sys.exit(1)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # 逐条评分
    results: list[dict] = []
    for i, record in enumerate(records, 1):
        task_id = record.get("task_id", "(unknown)")
        print(f"  [{i}/{len(records)}] {task_id}", end="  ", flush=True)
        result = score_record(record, client, args.model, system_prompt)
        results.append(result)
        if result.get("total_score") is not None:
            print(f"total={result['total_score']:.1f}  "
                  f"elapsed={result['elapsed_s']}s", flush=True)
        else:
            print(f"ERROR: {result.get('error', '?')[:60]}", flush=True)

    # 汇总
    summary = compute_summary(results)
    print_summary_table(summary, results)

    # 保存输出
    if args.output:
        out_path = Path(args.output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = PROJECT_ROOT / "data/evaluation"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"mi_quality_{ts}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = {
        "generated_at": datetime.now().isoformat(),
        "input_file": str(input_path),
        "model": args.model,
        "n_records": len(records),
        "summary": summary,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"[output] {out_path}")


if __name__ == "__main__":
    main()
