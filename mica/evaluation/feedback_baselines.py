"""Feedback-recovery baselines used to compare against MICA Critical Agent.

Both providers consume a failed Act-Agent trajectory and return one rewind
target plus an actionable intervention.  They deliberately do not use MI
probes, MICA skills, contrastive memory, or CriticalAgent reflection.

The LLM-as-judge provider is bound to the Act-Agent endpoint/model by
``from_act_config``.  This invariant is checked at construction time so model
generalisation experiments cannot accidentally use a stronger judge.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
from openai import OpenAI

from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mica.error_locator.tracerv2_locator import TracerV2Locator


def _canonical_model(model: str) -> str:
    """Normalise the OpenHands provider prefix without changing model identity."""
    return model.split("/", 1)[-1] if model.startswith("openai/") else model


def same_model_feedback_config(act_config: dict[str, Any]) -> dict[str, Any]:
    """Create a deterministic feedback config from the exact Act configuration."""
    if not act_config.get("model"):
        raise ValueError("act_config.model is required for a same-model feedback baseline")
    return {
        "model": _canonical_model(str(act_config["model"])),
        "base_url": act_config.get("base_url", "http://localhost:8000/v1"),
        "api_key": act_config.get("api_key", "token-mica"),
        "max_tokens": int(act_config.get("feedback_max_tokens", 1024)),
        "reasoning_effort": str(
            act_config.get("feedback_reasoning_effort", "low")
        ),
        "temperature": 0.0,
    }


@dataclass
class FeedbackAttribution:
    provider: str
    model: str
    error_step_id: str
    error_step_index: int
    reason: str
    recommendation: str
    feedback: str
    confidence: float | None = None
    raw_output: str = ""


class FailureFeedbackProvider(Protocol):
    name: str
    model: str

    def analyze(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        *,
        previous_feedback: str = "",
        test_failure_output: str = "",
    ) -> FeedbackAttribution: ...


def _format_feedback(
    provider: str,
    step_index: int,
    reason: str,
    recommendation: str,
) -> str:
    return (
        f"[{provider} feedback]\n"
        f"Rewind target: step {step_index}\n"
        f"Diagnosis: {reason}\n"
        f"Corrective guidance: {recommendation}\n\n"
        "Continue from before the identified step. Re-check the repository evidence "
        "and failing tests before editing, and do not repeat the diagnosed action."
    )


class AgentTracerFeedbackProvider:
    """AgentTracer-v2 Who&When attribution followed by direct textual feedback."""

    name = "agenttracer_v2"

    def __init__(
        self,
        act_config: dict[str, Any],
        *,
        locator: TracerV2Locator | None = None,
    ):
        self.config = same_model_feedback_config(act_config)
        self.model = self.config["model"]
        self._locator = locator or TracerV2Locator(self.config)

    def analyze(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        *,
        previous_feedback: str = "",
        test_failure_output: str = "",
    ) -> FeedbackAttribution:
        attr = self._locator.locate(meta, steps)
        reason = attr.mistake_reason
        recommendation = (
            "Replace the approach taken at this step with one grounded in the observed "
            "failure: inspect the relevant implementation and tests, verify the root "
            "cause, then make the smallest targeted change."
        )
        return FeedbackAttribution(
            provider=self.name,
            model=self.model,
            error_step_id=attr.mistake_step_id,
            error_step_index=attr.mistake_step_index,
            reason=reason,
            recommendation=recommendation,
            feedback=_format_feedback(
                "AgentTracer-v2", attr.mistake_step_index, reason, recommendation
            ),
            raw_output=attr.raw_output or "",
        )


_JUDGE_SYSTEM = """\
You are an LLM judge auditing a failed software-engineering agent trajectory.
Use only the task, actions, observations, and test failure supplied below.
Identify the earliest consequential wrong action, then provide concrete guidance
for a corrected retry. Do not use hidden reference patches or solutions.

Return exactly one JSON object:
{
  "verdict": "needs_revision",
  "mistake_step": <integer>,
  "confidence": <number from 0 to 1>,
  "critique": "<specific explanation of the error>",
  "recommendation": "<specific corrective action>"
}
Keep both critique and recommendation under 100 words so the JSON object is
complete within the output-token budget. Do not wrap the object in a code fence.
"""

_JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "failure_attribution",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["needs_revision"]},
                "mistake_step": {"type": "integer"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "critique": {"type": "string", "maxLength": 800},
                "recommendation": {"type": "string", "maxLength": 800},
            },
            "required": [
                "verdict",
                "mistake_step",
                "confidence",
                "critique",
                "recommendation",
            ],
            "additionalProperties": False,
        },
    },
}


def _format_trajectory(steps: list[TrajectoryStep], max_chars: int) -> str:
    blocks: list[str] = []
    for step in steps:
        blocks.append(
            f"[step {step.step_index}] {step.action_type}\n"
            f"ACTION: {(step.action_content or '')[:1200]}\n"
            f"OBSERVATION: {(step.observation or '')[:800]}"
        )
    text = "\n\n".join(blocks)
    if len(text) <= max_chars:
        return text
    # Preserve both the early hypothesis-forming steps and the terminal evidence.
    half = max_chars // 2
    return text[:half] + "\n\n[... middle trajectory truncated ...]\n\n" + text[-half:]


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _parse_partial_judge_output(raw: str) -> dict[str, Any]:
    """Recover auditable locator fields from a token-truncated JSON object.

    Some OpenAI-compatible servers accept ``maxLength`` in a JSON schema but
    do not enforce it during guided decoding.  A verbose judge can therefore
    reach ``max_tokens`` after emitting the selected step and most of the
    critique, but before closing the string or adding ``recommendation``.
    Preserve the model-selected location and case-specific diagnosis instead
    of treating this transport-level truncation as a failed localization.
    """

    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    step_match = re.search(r'"mistake_step"\s*:\s*(-?\d+)', text)
    critique_match = re.search(
        r'"critique"\s*:\s*"((?:\\.|[^"\\])*)', text, flags=re.DOTALL
    )
    if not step_match or not critique_match:
        return {}

    encoded = critique_match.group(1).rstrip("\\")
    try:
        critique = json.loads(f'"{encoded}"')
    except json.JSONDecodeError:
        critique = (
            encoded.replace(r'\"', '"')
            .replace(r"\n", "\n")
            .replace(r"\\", "\\")
        )
    critique = str(critique).strip()[:1600]
    if not critique:
        return {}

    confidence_match = re.search(
        r'"confidence"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))', text
    )
    confidence: float | None = None
    if confidence_match:
        try:
            confidence = float(confidence_match.group(1))
        except ValueError:
            confidence = None

    recommendation_match = re.search(
        r'"recommendation"\s*:\s*"((?:\\.|[^"\\])*)',
        text,
        flags=re.DOTALL,
    )
    recommendation = ""
    if recommendation_match:
        recommendation_encoded = recommendation_match.group(1).rstrip("\\")
        try:
            recommendation = json.loads(f'"{recommendation_encoded}"')
        except json.JSONDecodeError:
            recommendation = recommendation_encoded.replace(r'\"', '"')
    if not str(recommendation).strip():
        recommendation = (
            "Redo the localized step by directly addressing the judge critique, "
            "then inspect the target implementation and run issue-relevant tests."
        )

    return {
        "verdict": "needs_revision",
        "mistake_step": int(step_match.group(1)),
        "confidence": confidence,
        "critique": critique,
        "recommendation": str(recommendation).strip()[:1600],
        "parse_recovery": "token_truncated_json",
    }


def _message_text(message: Any) -> str:
    """Read final text from OpenAI-compatible content or reasoning fields."""

    content = getattr(message, "content", None)
    if content:
        return str(content).strip()
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None)
        if value:
            return str(value).strip()
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for name in ("reasoning_content", "reasoning"):
            if extra.get(name):
                return str(extra[name]).strip()
    return ""


class LLMJudgeFeedbackProvider:
    """Full-trajectory judge whose model and endpoint must equal the Act Agent."""

    name = "llm_as_judge"

    def __init__(
        self,
        act_config: dict[str, Any],
        judge_config: dict[str, Any] | None = None,
        *,
        client: Any | None = None,
    ):
        expected = same_model_feedback_config(act_config)
        supplied = expected if judge_config is None else {
            **expected,
            **judge_config,
            "model": _canonical_model(str(judge_config.get("model", expected["model"]))),
        }
        if supplied["model"] != expected["model"]:
            raise ValueError(
                "LLM-as-judge model must match Act Agent: "
                f"act={expected['model']!r}, judge={supplied['model']!r}"
            )
        if supplied["base_url"].rstrip("/") != expected["base_url"].rstrip("/"):
            raise ValueError(
                "LLM-as-judge endpoint must match Act Agent for the same-model baseline"
            )
        self.config = supplied
        self.model = expected["model"]
        self._max_chars = int(act_config.get("feedback_context_max_chars", 60000))
        self._client = client or OpenAI(
            api_key=supplied["api_key"],
            base_url=supplied["base_url"],
            http_client=httpx.Client(trust_env=False),
        )

    @classmethod
    def from_act_config(
        cls, act_config: dict[str, Any], *, client: Any | None = None
    ) -> "LLMJudgeFeedbackProvider":
        # Let __init__ derive the same-model config exactly once.  Passing the
        # already-canonicalized value back through __init__ strips a second
        # provider segment for model IDs such as ``openai/openai/gpt-oss-20b``
        # and incorrectly turns the judge into ``gpt-oss-20b`` while Act is
        # ``openai/gpt-oss-20b``.
        return cls(act_config, None, client=client)

    def analyze(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        *,
        previous_feedback: str = "",
        test_failure_output: str = "",
    ) -> FeedbackAttribution:
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps")
        user = (
            f"TASK:\n{meta.task_description}\n\n"
            f"FAILED TRAJECTORY:\n{_format_trajectory(steps, self._max_chars)}\n\n"
            f"TEST FAILURE:\n{test_failure_output[-4000:] or '(not available)'}\n\n"
            f"PREVIOUS FEEDBACK:\n{previous_feedback[-2000:] or '(first attempt)'}"
        )
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            max_tokens=int(self.config.get("max_tokens", 1024)),
            temperature=0.0,
            reasoning_effort=str(self.config.get("reasoning_effort", "low")),
            response_format=_JUDGE_RESPONSE_FORMAT,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = _message_text(response.choices[0].message)
        data = _parse_json_object(raw) or _parse_partial_judge_output(raw)
        if not data.get("critique") or not data.get("recommendation"):
            raise ValueError(f"LLM judge returned incomplete JSON: {raw[:300]}")
        try:
            step_index = int(data["mistake_step"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"LLM judge returned invalid mistake_step: {raw[:300]}") from exc
        valid_indexes = [step.step_index for step in steps]
        step_index = min(max(step_index, min(valid_indexes)), max(valid_indexes))
        target = next(
            (step for step in steps if step.step_index == step_index),
            min(steps, key=lambda step: abs(step.step_index - step_index)),
        )
        reason = str(data["critique"]).strip()
        recommendation = str(data["recommendation"]).strip()
        confidence_raw = data.get("confidence")
        try:
            confidence = max(0.0, min(1.0, float(confidence_raw)))
        except (TypeError, ValueError):
            confidence = None
        return FeedbackAttribution(
            provider=self.name,
            model=self.model,
            error_step_id=target.step_id,
            error_step_index=target.step_index,
            reason=reason,
            recommendation=recommendation,
            feedback=_format_feedback(
                "LLM-as-judge", target.step_index, reason, recommendation
            ),
            confidence=confidence,
            raw_output=raw,
        )


class AdaMASTFeedbackProvider:
    """Convert a frozen train-only taxonomy into step-level recovery feedback.

    This is the auditable AdaMAST-inspired ablation used in this repository,
    not a claim of reproducing the complete AdaMAST system.  It makes no LLM
    call and therefore never regenerates a task diagnosis during replay.
    """

    name = "adamast_inspired_recovery"

    def __init__(self, act_config: dict[str, Any], taxonomy_path: str | Path):
        path = Path(taxonomy_path).resolve()
        if not path.is_file():
            raise ValueError(f"AdaMAST frozen taxonomy does not exist: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "frozen":
            raise ValueError("AdaMAST taxonomy must have status='frozen'")
        codes = payload.get("codes")
        if not isinstance(codes, list) or not codes:
            raise ValueError("AdaMAST taxonomy must contain at least one failure code")
        formal_test_ids = {
            str(value)
            for value in act_config.get("formal_test_ids", [])
            if str(value)
        }
        overlap = formal_test_ids.intersection(
            str(value) for value in payload.get("source_task_ids", [])
        )
        if overlap:
            raise ValueError(
                "AdaMAST taxonomy leaks formal test IDs: "
                + ", ".join(sorted(overlap)[:10])
            )
        self.model = _canonical_model(
            str(act_config.get("model") or payload.get("model") or "")
        )
        self.taxonomy_path = path
        self.taxonomy = payload
        self.codes = codes

    @staticmethod
    def _is_code_change(step: TrajectoryStep) -> bool:
        action_type = str(step.action_type or "").lower()
        content = str(step.action_content or "").lower()
        return (
            any(token in action_type for token in ("edit", "file_editor", "write", "patch"))
            or any(
                token in content
                for token in ("apply_patch", "str_replace", "create_file", "cat >", "sed -i")
            )
        )

    def analyze(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        *,
        previous_feedback: str = "",
        test_failure_output: str = "",
    ) -> FeedbackAttribution:
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps")
        target = next((step for step in steps if self._is_code_change(step)), None)
        if target is None:
            # Same checkpoint policy as the frozen runtime monitor: after the
            # initial exploration, before an unbounded attempt continues.
            target = steps[min(2, len(steps) - 1)]
        guidance = []
        for row in self.codes:
            code = str(row.get("code") or "").strip()
            mitigation = str(row.get("mitigation") or "").strip()
            if code and mitigation:
                guidance.append(f"{code}: {mitigation}")
        recommendation = (
            "Apply the frozen train-only failure taxonomy before changing code: "
            + " ".join(guidance)
        )
        reason = (
            "The frozen AdaMAST-inspired taxonomy requires recovery before the "
            "first code-changing action so persistent A/B/C failure modes are "
            "checked before rebuilding the patch."
        )
        return FeedbackAttribution(
            provider=self.name,
            model=self.model,
            error_step_id=target.step_id,
            error_step_index=target.step_index,
            reason=reason,
            recommendation=recommendation,
            feedback=_format_feedback(
                "AdaMAST-inspired", target.step_index, reason, recommendation
            ),
            raw_output=json.dumps(
                {
                    "taxonomy_path": str(self.taxonomy_path),
                    "taxonomy_method": self.taxonomy.get("method"),
                    "taxonomy_status": self.taxonomy.get("status"),
                    "selected_checkpoint": target.step_index,
                },
                sort_keys=True,
            ),
        )


def build_feedback_provider(
    method: str,
    act_config: dict[str, Any],
    *,
    taxonomy_path: str | Path | None = None,
) -> FailureFeedbackProvider:
    if method == "agenttracer":
        return AgentTracerFeedbackProvider(act_config)
    if method == "llm_judge":
        return LLMJudgeFeedbackProvider.from_act_config(act_config)
    if method in {"adamast", "adamast_inspired"}:
        if taxonomy_path is None:
            raise ValueError("AdaMAST feedback-recovery requires --adaptive-taxonomy")
        return AdaMASTFeedbackProvider(act_config, taxonomy_path)
    raise ValueError(f"Unknown feedback baseline: {method}")
