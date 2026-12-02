#!/usr/bin/env python3
"""Inspect one train-only CA proposal without mutating the skill library."""

from __future__ import annotations

import json
import sys
from pathlib import Path


REPO = Path("/root/MICA/code_ready")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from backfill_yingboyun_successful_analysis_skills import (  # noqa: E402
    latest_results,
    original_trajectory,
    selected_error_type,
)
from run_ca_rewind_loop import build_critical_agent, load_config  # noqa: E402
from mica.critical_agent.critical_agent import (  # noqa: E402
    _extract_json,
    _message_text,
    _normalize_significance_payload,
)
from mica.utils.prompt_loader import load_prompt  # noqa: E402


root = Path(
    "/root/data/mica_experiments/yingboyun_lite_skills_training/"
    "artifacts/gptoss20b/swe_lite"
)
rows = latest_results(root / "work/results/results.jsonl")
row = next(value for value in rows.values() if value.get("final_success") is True)
step_id, error_type = selected_error_type(row)
source = original_trajectory(root, row)
cfg = load_config(str(root / "work/config.yaml"))
ca = build_critical_agent(
    cfg,
    skills_dir=str(root / "skills"),
    library_path=None,
    enable_thinking=True,
    memory_dir=str(root / "memory"),
    use_contrastive_memory=True,
    require_real_mi_hooks=True,
)

original_analysis = ca._run_analysis


def traced_analysis(*args, **kwargs):
    value = original_analysis(*args, **kwargs)
    print(json.dumps({
        "event": "analysis_response",
        "length": len(value),
        "prefix": value[:1000],
    }, ensure_ascii=False), flush=True)
    return value


def traced_significance(value):
    prompt = load_prompt("§CA-SIGNIFICANCE-01", analysis_report=value[:3000])
    response = ca._client.chat.completions.create(
        model=ca.config["model"],
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    message = response.choices[0].message
    raw = _message_text(message) or "{}"
    result = _normalize_significance_payload(_extract_json(raw))
    print(json.dumps({
        "event": "significance_result",
        "analysis_length": len(value),
        "finish_reason": response.choices[0].finish_reason,
        "content": getattr(message, "content", None),
        "reasoning": getattr(message, "reasoning", None),
        "model_extra": getattr(message, "model_extra", None),
        "selected_text": raw,
        "result": result,
    }, ensure_ascii=False), flush=True)
    return result


ca._run_analysis = traced_analysis
ca._check_significance = traced_significance
proposal = ca.evolve(str(source), step_id, error_type)
print(json.dumps({
    "event": "proposal",
    "task_id": row["task_id"],
    "step_id": step_id,
    "error_type": error_type,
    "skill_decision": proposal.skill_decision,
    "judge_correct": proposal.judge_correct,
    "judge_score": proposal.judge_score,
    "mechanism_length": len(proposal.mechanism_explanation or ""),
}, ensure_ascii=False), flush=True)
