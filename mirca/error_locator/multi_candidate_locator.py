"""
multi_candidate_locator.py — Phase 1 召回阶段：LLM 输出 4-6 个候选错误步骤。

对应 5.28todo.md §1.1 召回阶段重构：
- 输入：失败轨迹的 meta + steps
- 输出：MultiCandidateAttribution，包含 4-6 个候选步骤，每步带 error_type_hint
- prompt 设计参考 DirectLLMLocator v2（根因 vs 症状区分），扩展为多步输出
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

# Keywords indicating environment/setup steps that are almost never the true root cause.
# MI probes show high entropy at these steps (model surprised by env errors) which biases
# Phase 2 scoring toward them incorrectly. Confidence is multiplied by 0.4 for such steps.
_ENV_STEP_KEYWORDS = (
    "pip install", "pip3 install", "conda install", "apt-get install", "apt install",
    "ModuleNotFoundError", "ImportError", "No module named",
    "command not found", "No such file or directory",
    "Permission denied",
    "requirement already satisfied",
    "successfully installed",
    "collecting ", "downloading ",
)

# 11 canonical error type names (for validation)
_CANONICAL_ERROR_TYPES = {
    "early_commitment",
    "context_ignorance",
    "goal_drift",
    "attention_sink",
    "representation_collapse",
    "overconfident_hallucination",
    "cot_unfaithfulness",
    "shortcut_reasoning",
    "tool_planning_inconsistency",
    "knowledge_boundary_exceeded",
    "copy_suppression_failure",
}

# Phase 1 recall prompt — asks for 4-6 candidates, sorted by likelihood
_MULTI_CANDIDATE_SYSTEM = """\
You are an expert software engineering agent debugger. Analyze the execution trajectory \
of a coding agent that FAILED to fix a software bug. Identify 4-6 candidate steps that \
could be the ROOT CAUSE — where the agent first made a wrong decision.

CRITICAL DISTINCTION — root cause vs symptom:
- ROOT CAUSE: the step where the agent FIRST committed to a wrong approach (e.g., edited \
the wrong file, formed an incorrect hypothesis, ignored a key error message, made an \
irreversible commitment to a bad strategy).
- SYMPTOM: a later step where the failure becomes visible (tests fail, exception thrown). \
Do NOT list symptom steps.

Signs of a root cause step:
1. Agent modifies the WRONG file or function.
2. Agent forms an incorrect hypothesis and acts on it without verifying.
3. Agent ignores or misreads a critical error message.
4. Agent makes an irreversible commitment that forecloses the correct path.
5. Agent skips a necessary diagnostic step and proceeds with a wrong assumption.

IMPORTANT — do NOT list these as root causes:
- Environment setup steps (pip install, conda install, apt-get): these are symptoms of an earlier
  planning failure, not the root cause. The agent could not have fixed the environment differently.
- Steps where the agent encounters ModuleNotFoundError / ImportError from a missing dependency:
  these are consequences of a prior wrong decision about which approach to take.

Error type hints (pick the closest match for each candidate):
- early_commitment: commits to wrong approach in early steps
- context_ignorance: acts without reading key files/context
- goal_drift: drifts from original task goal in long trajectories
- overconfident_hallucination: confidently uses non-existent API/function
- cot_unfaithfulness: thinking block reasoning contradicts actual execution
- shortcut_reasoning: uses keywords/patterns instead of real code logic
- tool_planning_inconsistency: plans to use tool A but actually calls tool B
- knowledge_boundary_exceeded: wrong assumption about unfamiliar library
- copy_suppression_failure: copies wrong identifier from context
- representation_collapse: repetitive actions with degrading quality
- attention_sink: stuck on semantically empty tokens/content

Output ONLY a JSON object (no markdown, no explanation outside JSON):
{
  "candidate_steps": [
    {
      "step_index": <integer>,
      "reason": "<what the agent did wrong at this step and why it could cause downstream failure>",
      "error_type_hint": "<one of the 11 error type names>",
      "confidence": <float 0.0-1.0>
    }
  ],
  "analysis_note": "<optional brief note about the overall failure pattern>"
}

List 4-6 candidates, sorted by confidence (highest first).\
"""

_MULTI_CANDIDATE_USER_TEMPLATE = """\
Software Task: {task}

{training_supervision}

The agent failed to complete this task. Here is the full execution trajectory:

{steps_text}

ANALYSIS STEPS:
1. What is the correct approach to fix this bug? (think briefly)
2. At which steps did the agent deviate from or fail to take the correct approach?
3. List 4-6 candidate root cause steps, sorted by how likely each is to be the TRUE root cause.

Output only JSON: {{"candidate_steps": [...], "analysis_note": "..."}}\
"""

_GROUND_TRUTH_TRAINING_TEMPLATE = """\
TRAINING-ONLY GROUND-TRUTH SUPERVISION:
The following reference solution patch is available because this case belongs to the
training split and an earlier recovery attempt did not succeed. Use it to understand
the correct implementation direction, then locate 4-6 ACTUAL steps in the supplied
trajectory where the agent first diverged from that direction. Do not invent a step,
do not return a diff hunk as a step, and prefer the earliest causal deviation over a
later test-failure symptom.

<reference_solution_patch>
{ground_truth_solution}
</reference_solution_patch>
"""


def _format_steps_for_candidates(steps) -> str:
    """Format trajectory steps for multi-candidate prompt (slightly more detail than single-step)."""
    lines = []
    for s in steps:
        action_text = (s.action_content or "").strip()[:500]
        obs_text = (s.observation or "").strip()[:250]
        lines.append(f"Step {s.step_index} ({s.action_type}):")
        lines.append(f"  Action: {action_text}")
        if obs_text:
            lines.append(f"  Result: {obs_text}")
    return "\n".join(lines)


def _parse_candidates_json(raw: str) -> dict[str, Any]:
    """Parse multi-candidate LLM output, tolerating <think> blocks and markdown fences."""
    raw = raw.strip()
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[-1].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


@dataclass
class CandidateStep:
    step_index: int
    step_id: str
    reason: str
    error_type_hint: str   # one of 11 canonical types (or "other")
    confidence: float      # 0.0-1.0, from LLM output


@dataclass
class MultiCandidateAttribution:
    candidates: list[CandidateStep]
    analysis_note: str = ""
    raw_output: str = ""

    @property
    def best_candidate(self) -> CandidateStep | None:
        return self.candidates[0] if self.candidates else None


class MultiCandidateLocator:
    """
    Phase 1 召回定位器：使用 LLM 一次性输出 4-6 个候选根因步骤。

    与 DirectLLMLocator v2 的区别：
    - 输出多个候选步骤（不是单一步骤）
    - 每个候选附带 error_type_hint（11 类中选一）
    - 候选按置信度排序，供 Phase 2 精确化阶段逐一分析
    """

    def __init__(self, config: dict[str, Any]):
        import httpx
        from openai import OpenAI

        self._client = OpenAI(
            api_key=config.get("api_key", "local-placeholder"),
            base_url=config.get("base_url", "http://localhost:8000/v1"),
            http_client=httpx.Client(trust_env=False),
        )
        self._model = config.get("model", "Qwen3.6-35B-A3B")
        self._max_tokens = config.get("max_tokens", 1024)
        self._is_local = "localhost" in config.get("base_url", "http://localhost:8000/v1")

    def locate(
        self,
        meta,
        steps: list,
        n_candidates: int = 5,
        max_retries: int = 3,
        ground_truth_solution: str | None = None,
    ) -> MultiCandidateAttribution:
        """
        Run Phase 1 recall: output 4-6 candidate error steps from the trajectory.

        Returns MultiCandidateAttribution with candidates sorted by confidence.
        On complete failure, falls back to evenly-spaced steps.
        """
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps.")

        steps_text = _format_steps_for_candidates(steps)
        training_supervision = ""
        if ground_truth_solution is not None:
            if not str(ground_truth_solution).strip():
                raise ValueError("ground-truth-assisted localization received an empty patch")
            training_supervision = _GROUND_TRUTH_TRAINING_TEMPLATE.format(
                ground_truth_solution=str(ground_truth_solution).strip(),
            )
        messages = [
            {"role": "system", "content": _MULTI_CANDIDATE_SYSTEM},
            {"role": "user", "content": _MULTI_CANDIDATE_USER_TEMPLATE.format(
                task=meta.task_description,
                training_supervision=training_supervision,
                steps_text=steps_text,
            )},
        ]
        extra = (
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
            if self._is_local else {}
        )

        for attempt in range(1, max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=self._max_tokens,
                    temperature=0.0,
                    **extra,
                )
                raw = (resp.choices[0].message.content or "").strip()
                data = _parse_candidates_json(raw)

                raw_candidates = data.get("candidate_steps", [])
                if raw_candidates:
                    candidates = self._parse_candidate_list(raw_candidates, steps)
                    if candidates:
                        return MultiCandidateAttribution(
                            candidates=candidates,
                            analysis_note=data.get("analysis_note", ""),
                            raw_output=raw,
                        )

                if attempt < max_retries:
                    time.sleep(1)

            except Exception as exc:
                if attempt < max_retries:
                    time.sleep(2)
                else:
                    break

        # Fallback: evenly spaced steps across the trajectory
        return self._fallback_candidates(steps)

    def _parse_candidate_list(
        self,
        raw_candidates: list[dict],
        steps: list,
    ) -> list[CandidateStep]:
        """Parse and validate candidate list from LLM output."""
        result = []
        seen_indices = set()

        for item in raw_candidates:
            if not isinstance(item, dict):
                continue
            step_idx = item.get("step_index")
            reason = item.get("reason", "")
            error_type_hint = item.get("error_type_hint", "other")
            confidence = float(item.get("confidence", 0.5))

            if step_idx is None or not reason:
                continue

            step_idx = int(step_idx)
            step_idx = max(1, min(step_idx, len(steps)))

            if step_idx in seen_indices:
                continue
            seen_indices.add(step_idx)

            # Find the actual step object
            target = next(
                (s for s in steps if s.step_index == step_idx),
                steps[step_idx - 1],
            )

            # Validate/normalize error_type_hint
            if error_type_hint not in _CANONICAL_ERROR_TYPES:
                error_type_hint = "other"

            # Downweight environment/setup steps: MI probes show high entropy at these
            # steps (model surprised by unexpected env errors), causing systematic bias.
            step_text = f"{target.action_content or ''} {target.observation or ''}".lower()
            if any(kw.lower() in step_text for kw in _ENV_STEP_KEYWORDS):
                confidence *= 0.4

            result.append(CandidateStep(
                step_index=step_idx,
                step_id=target.step_id,
                reason=reason,
                error_type_hint=error_type_hint,
                confidence=max(0.0, min(1.0, confidence)),
            ))

        # Sort by confidence descending
        result.sort(key=lambda c: c.confidence, reverse=True)
        return result

    def _fallback_candidates(self, steps: list) -> MultiCandidateAttribution:
        """Fallback: 5 evenly-spaced steps when LLM output fails completely."""
        n = len(steps)
        indices = [max(0, int(n * f)) for f in [0.1, 0.25, 0.4, 0.6, 0.75]]
        candidates = []
        for i in indices:
            s = steps[min(i, n - 1)]
            candidates.append(CandidateStep(
                step_index=s.step_index,
                step_id=s.step_id,
                reason="[fallback] LLM output failed; using evenly-spaced step",
                error_type_hint="other",
                confidence=0.2,
            ))
        return MultiCandidateAttribution(
            candidates=candidates,
            analysis_note="[fallback] MultiCandidateLocator LLM call failed",
        )
