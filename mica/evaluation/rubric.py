"""
rubric.py — TODO 4.3.2a：MI 解释质量 Rubric 定义

定义 CriticalAgent 分析质量的 4 维度评分标准：
  1. localization_accuracy    (30 分) — step 定位是否指向真实根因
  2. error_type_correctness   (20 分) — error_type 分类是否准确
  3. mi_explanation_credibility (25 分) — MI 解释与 agent 行为是否一致、有具体证据
  4. feedback_actionability   (25 分) — feedback 是否包含可执行的格式化指令

总分 100 分（各维度满分 × 权重求和）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 合法 error_type 枚举（8 种）
# ---------------------------------------------------------------------------

VALID_ERROR_TYPES: list[str] = [
    "early_commitment",
    "context_ignorance",
    "goal_drift",
    "tool_misuse",
    "reasoning_gap",
    "verification_skip",
    "over_generalization",
    "under_specification",
]

# ---------------------------------------------------------------------------
# 各维度权重（满分 100）
# ---------------------------------------------------------------------------

DIMENSION_WEIGHTS: dict[str, int] = {
    "localization_accuracy":       30,
    "error_type_correctness":      20,
    "mi_explanation_credibility":  25,
    "feedback_actionability":      25,
}

# ---------------------------------------------------------------------------
# Rubric 维度描述（供 LLM-as-Judge 的 system prompt 使用）
# ---------------------------------------------------------------------------

DIMENSION_DESCRIPTIONS: dict[str, str] = {
    "localization_accuracy": (
        "Evaluate whether the predicted_step_id points to the true root-cause step.\n"
        "Scoring scale (0–1):\n"
        "  1.0  — Exact match: predicted step is the ground-truth error step.\n"
        "  0.5  — Adjacent/plausible: predicted step is within ±1 step of ground truth,\n"
        "         or captures a closely related causal event.\n"
        "  0.0  — Wrong: predicted step is unrelated to the actual failure point.\n"
        "Weight: 30 points."
    ),
    "error_type_correctness": (
        "Evaluate whether the predicted_error_type matches the ground-truth error type.\n"
        f"Valid types: {', '.join(VALID_ERROR_TYPES)}.\n"
        "Scoring scale (0–1):\n"
        "  1.0  — Exact match with ground-truth error type.\n"
        "  0.5  — Semantically close but not identical (e.g., 'goal_drift' vs 'early_commitment'\n"
        "         when both describe a planning-level failure).\n"
        "  0.0  — Incorrect or missing error type.\n"
        "Weight: 20 points."
    ),
    "mi_explanation_credibility": (
        "Evaluate whether the MI explanation (tracer_mistake_reason) is credible and\n"
        "grounded in the actual agent behaviour observed in the trajectory.\n"
        "Scoring scale (0–1):\n"
        "  1.0  — Explanation cites specific evidence: step number, file path, function name,\n"
        "         or concrete action content; logically consistent with the trajectory.\n"
        "  0.5  — Partially grounded: some concrete reference present, but missing key\n"
        "         evidence or contains a minor logical inconsistency.\n"
        "  0.0  — Vague, generic, or contradicts the trajectory; no concrete evidence.\n"
        "Weight: 25 points."
    ),
    "feedback_actionability": (
        "Evaluate whether the feedback to the Act Agent contains a concrete, executable\n"
        "instruction in the format: 'At step N, edit FILE, instead of X do Y'.\n"
        "Scoring scale (0–1):\n"
        "  1.0  — Feedback includes: step number reference, file/function identifier,\n"
        "         clear 'instead of X do Y' contrast, and an actionable edit directive.\n"
        "  0.5  — Feedback is directional (names a step or file) but lacks a precise\n"
        "         'instead of X do Y' contrast or is missing one key component.\n"
        "  0.0  — Feedback is vague, generic, or provides no concrete action to take.\n"
        "Weight: 25 points."
    ),
}

# ---------------------------------------------------------------------------
# JSON Schema（用于 LLM response_format / 外部验证）
# ---------------------------------------------------------------------------

JUDGE_OUTPUT_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "MIQualityJudgeOutput",
    "description": (
        "Output schema for LLM-as-Judge evaluation of CriticalAgent MI analysis quality."
    ),
    "type": "object",
    "required": [
        "localization_accuracy",
        "error_type_correctness",
        "mi_explanation_credibility",
        "feedback_actionability",
        "reasoning",
    ],
    "properties": {
        "localization_accuracy": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Score [0, 0.5, 1.0]: whether predicted_step_id matches ground-truth error step."
            ),
        },
        "error_type_correctness": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Score [0, 0.5, 1.0]: whether predicted_error_type matches ground-truth error type."
            ),
        },
        "mi_explanation_credibility": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Score [0, 0.5, 1.0]: whether MI explanation is grounded in trajectory evidence."
            ),
        },
        "feedback_actionability": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Score [0, 0.5, 1.0]: whether feedback contains executable 'At step N, edit FILE, "
                "instead of X do Y' instruction."
            ),
        },
        "reasoning": {
            "type": "string",
            "description": (
                "Free-text justification for each dimension score, citing specific evidence "
                "from the trajectory or analysis."
            ),
        },
    },
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# Dataclass 表示单条评分结果
# ---------------------------------------------------------------------------


@dataclass
class DimensionScores:
    """Raw [0–1] scores for each rubric dimension."""
    localization_accuracy: float = 0.0
    error_type_correctness: float = 0.0
    mi_explanation_credibility: float = 0.0
    feedback_actionability: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "localization_accuracy": self.localization_accuracy,
            "error_type_correctness": self.error_type_correctness,
            "mi_explanation_credibility": self.mi_explanation_credibility,
            "feedback_actionability": self.feedback_actionability,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DimensionScores":
        return cls(
            localization_accuracy=float(d.get("localization_accuracy", 0.0)),
            error_type_correctness=float(d.get("error_type_correctness", 0.0)),
            mi_explanation_credibility=float(d.get("mi_explanation_credibility", 0.0)),
            feedback_actionability=float(d.get("feedback_actionability", 0.0)),
        )


@dataclass
class MIQualityScore:
    """Complete quality score for one CriticalAgent analysis record."""
    task_id: str
    scores: DimensionScores
    total_score: float          # weighted sum, 0–100
    reasoning: str
    # raw fields for traceability
    predicted_step_id: str | None = None
    predicted_error_type: str | None = None
    ground_truth_error_step: str | None = None
    ground_truth_error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "score_by_dimension": self.scores.to_dict(),
            "total_score": self.total_score,
            "reasoning": self.reasoning,
            "predicted_step_id": self.predicted_step_id,
            "predicted_error_type": self.predicted_error_type,
            "ground_truth_error_step": self.ground_truth_error_step,
            "ground_truth_error_type": self.ground_truth_error_type,
        }


# ---------------------------------------------------------------------------
# Rubric helper: compute weighted total score from DimensionScores
# ---------------------------------------------------------------------------


def compute_total_score(scores: DimensionScores) -> float:
    """Compute weighted total score (0–100) from dimension raw scores (0–1)."""
    total = 0.0
    for dim, weight in DIMENSION_WEIGHTS.items():
        raw = getattr(scores, dim, 0.0)
        # clamp to [0, 1]
        raw = max(0.0, min(1.0, float(raw)))
        total += raw * weight
    return round(total, 2)


# ---------------------------------------------------------------------------
# Build system prompt for LLM-as-Judge
# ---------------------------------------------------------------------------


def build_judge_system_prompt() -> str:
    """Build the system prompt that instructs the LLM judge on the 4-dimension rubric."""
    lines = [
        "You are an expert evaluator assessing the quality of a CriticalAgent's "
        "mechanistic interpretability (MI) analysis of a failed software-engineering "
        "agent trajectory.",
        "",
        "You will be given:",
        "  1. A snippet of the failed trajectory (key steps).",
        "  2. The CriticalAgent's analysis: predicted error step, predicted error type, "
        "     MI explanation (tracer_mistake_reason), and feedback to the Act Agent.",
        "  3. Ground truth: the actual error step and error type.",
        "",
        "Score the analysis on the following 4 dimensions. "
        "Each dimension raw score MUST be one of: 0.0, 0.5, or 1.0.",
        "",
    ]
    for i, (dim, desc) in enumerate(DIMENSION_DESCRIPTIONS.items(), 1):
        weight = DIMENSION_WEIGHTS[dim]
        lines.append(f"## Dimension {i}: {dim}  (weight: {weight} points)")
        lines.append(desc)
        lines.append("")

    lines += [
        "## Output format",
        "Respond with a single JSON object (no markdown fences) conforming to this schema:",
        json.dumps(JUDGE_OUTPUT_SCHEMA, indent=2),
        "",
        "Important rules:",
        "  - Each numeric score MUST be exactly 0.0, 0.5, or 1.0 (no other values).",
        "  - 'reasoning' must cite specific evidence (step numbers, file names, quotes) "
        "for each dimension.",
        "  - Do NOT output anything outside the JSON object.",
    ]
    return "\n".join(lines)


def build_judge_user_prompt(
    task_id: str,
    trajectory_snippet: str,
    predicted_step_id: str | None,
    predicted_error_type: str | None,
    tracer_mistake_reason: str | None,
    feedback: str | None,
    ground_truth_error_step: str | None,
    ground_truth_error_type: str | None,
) -> str:
    """Build the per-record user prompt for the LLM judge."""
    lines = [
        f"## Task ID: {task_id}",
        "",
        "### Trajectory snippet (key steps)",
        trajectory_snippet or "(no trajectory snippet provided)",
        "",
        "### CriticalAgent analysis",
        f"- predicted_step_id:      {predicted_step_id or '(not provided)'}",
        f"- predicted_error_type:   {predicted_error_type or '(not provided)'}",
        f"- tracer_mistake_reason:  {tracer_mistake_reason or '(not provided)'}",
        "",
        "### Feedback to Act Agent",
        feedback or "(not provided)",
        "",
        "### Ground truth",
        f"- error_step_id:   {ground_truth_error_step or '(not provided)'}",
        f"- error_type:      {ground_truth_error_type or '(not provided)'}",
        "",
        "Now score the analysis on the 4 rubric dimensions. "
        "Return a single JSON object with keys: localization_accuracy, "
        "error_type_correctness, mi_explanation_credibility, feedback_actionability, reasoning.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API summary
# ---------------------------------------------------------------------------

__all__ = [
    "VALID_ERROR_TYPES",
    "DIMENSION_WEIGHTS",
    "DIMENSION_DESCRIPTIONS",
    "JUDGE_OUTPUT_SCHEMA",
    "DimensionScores",
    "MIQualityScore",
    "compute_total_score",
    "build_judge_system_prompt",
    "build_judge_user_prompt",
]
