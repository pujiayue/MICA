"""
error_type_classifier.py — LLM-based 11-class error type classifier.

替换 _KEYWORD_MAP 关键词匹配（准确率 ~9%）。
接口：classify(reason_text, step_action, step_obs) → ErrorTypeResult
方法：LLM one-shot 分类，包含 11 类定义 + 每类 2 个 SWE-bench 典型示例
目标准确率：40-60%（从当前 ~9% 提升）

对应 5.28todo.md §2.1 和 error_localization_analysis.md §3.2
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any


_CANONICAL_ERROR_TYPES = [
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
]

_CLASSIFIER_SYSTEM = """\
You are a software agent failure analyst. Classify the error type of a coding agent's \
failure step. Choose exactly ONE error type from the 11 categories below.

=== 11 Error Type Definitions with SWE-bench Examples ===

1. early_commitment
   Definition: Agent commits to a wrong approach in the first 1/3 of steps and all \
subsequent steps follow this incorrect premise.
   SWE-bench examples:
   - "Agent immediately decided to add a new parameter to the function signature at step 2 \
without exploring the codebase to verify this was the right fix"
   - "Agent committed to modifying the wrong file in step 3 and spent all remaining steps \
trying to make that incorrect approach work"

2. context_ignorance
   Definition: Agent makes decisions without reading key files, error messages, or context \
that would have revealed the correct approach.
   SWE-bench examples:
   - "Agent only viewed the first 30 lines of models.py but made changes based on \
incomplete understanding of the full class hierarchy"
   - "Agent did not check the test file to understand expected behavior before modifying \
the implementation, leading to incompatible changes"

3. goal_drift
   Definition: In long trajectories (20+ steps), agent gradually drifts from the original \
task goal, addressing symptoms rather than the root bug.
   SWE-bench examples:
   - "Agent started fixing a deprecation warning instead of the actual AttributeError that \
caused the test failure"
   - "Agent spent 15 steps refactoring unrelated code after losing track of the original \
bug report requirements"

4. attention_sink
   Definition: Agent's attention gets stuck on semantically empty tokens, repeated \
delimiters, or low-information content rather than the relevant code.
   SWE-bench examples:
   - "Agent kept focusing on the comment lines and whitespace in the file rather than the \
actual logic that needed changing"
   - "Agent repeatedly processed the import statements at the top of the file while \
ignoring the function body where the bug was located"

5. representation_collapse
   Definition: After many repetitive operations, agent's internal state degrades — \
outputs become repetitive, quality drops, agent gets stuck in loops.
   SWE-bench examples:
   - "Agent attempted to restore the same broken code pattern 4 times in a row with \
minimal variation, indicating degraded internal state"
   - "Agent's responses became increasingly generic and less specific to the actual task \
after 30+ identical file-reading operations"

6. overconfident_hallucination
   Definition: Agent confidently uses non-existent API functions, incorrect method \
signatures, or fabricated library behaviors without verification.
   SWE-bench examples:
   - "Agent called DataFrame.apply_transform() which does not exist in the pandas API, \
apparently confusing it with apply()"
   - "Agent assumed that the library's connect() function accepted a timeout parameter \
based on incorrect prior knowledge"

7. cot_unfaithfulness
   Definition: Agent's thinking/reasoning block describes one approach but the actual \
tool calls or code edits implement something different.
   SWE-bench examples:
   - "Agent's <think> block correctly identified that get_user() needed to be fixed, but \
the actual edit modified set_user() instead"
   - "Agent reasoned that it should check the database connection first, but skipped that \
step in the actual execution and went directly to modifying the query"

8. shortcut_reasoning
   Definition: Agent uses surface-level pattern matching (keywords, file names, error \
strings) instead of understanding the actual code logic.
   SWE-bench examples:
   - "Agent modified the file named 'cache.py' because the error message contained 'cache', \
but the actual bug was in the serializer"
   - "Agent edited the test file because it had the word 'error' in the filename, without \
tracing the actual error source"

9. tool_planning_inconsistency
   Definition: Agent plans to use one tool/approach in reasoning but actually calls a \
different tool, or plans multiple steps but skips critical ones.
   SWE-bench examples:
   - "Agent stated it would use grep to find all usages of the function before modifying \
it, but directly edited the file without doing the search"
   - "Agent planned to run the tests to verify the fix but submitted without executing any \
test commands"

10. knowledge_boundary_exceeded
    Definition: Agent makes incorrect assumptions about an unfamiliar library, framework, \
or API, treating it as if it works like a different familiar system.
    SWE-bench examples:
    - "Agent treated Django ORM methods as if they were SQLAlchemy methods, calling \
session.query() which does not exist in Django"
    - "Agent assumed asyncio.run() could be nested inside an async function, which is \
incorrect Python behavior"

11. copy_suppression_failure
    Definition: Agent incorrectly copies or reuses identifiers, variable names, or code \
snippets from the context, applying them to the wrong location.
    SWE-bench examples:
    - "Agent copied the variable name from an adjacent function and used it in the wrong \
scope, causing a NameError"
    - "Agent reused the error handling pattern from a previous step verbatim, but the new \
context required different exception types"

=== Output Format ===
Output ONLY a JSON object:
{
  "error_type": "<exact type name from the 11 above>",
  "confidence": <float 0.0-1.0>,
  "evidence": "<brief quote from the input that supports this classification>",
  "reasoning": "<1-2 sentences explaining why this type fits>"
}
If none fit well, use the closest match with confidence < 0.4.\
"""

_CLASSIFIER_USER_TEMPLATE = """\
Classify the error type for this failed agent step:

ERROR REASON (from error locator):
{reason_text}

STEP ACTION (what the agent actually did):
{step_action}

STEP OBSERVATION (what the agent saw):
{step_obs}

Output only JSON with error_type, confidence, evidence, reasoning.\
"""


def _parse_classifier_json(raw: str) -> dict[str, Any]:
    """Parse classifier LLM output."""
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
class ErrorTypeResult:
    error_type: str      # canonical type name
    confidence: float    # 0.0-1.0
    evidence: str        # brief quote supporting the classification
    reasoning: str = ""  # 1-2 sentences of explanation


class ErrorTypeClassifier:
    """
    LLM-based error type classifier (11 classes).

    Replaces the keyword-matching _KEYWORD_MAP in selector.py.
    Uses few-shot SWE-bench examples in the system prompt for each error type.
    Expected accuracy: 40-60% (vs ~9% for keyword matching).
    """

    def __init__(self, config: dict[str, Any]):
        import httpx
        from openai import OpenAI

        self._client = OpenAI(
            api_key=config.get("api_key", "token-mica"),
            base_url=config.get("base_url", "http://localhost:8000/v1"),
            http_client=httpx.Client(trust_env=False),
        )
        self._model = config.get("model", "Qwen3.6-35B-A3B")
        self._max_tokens = config.get("max_tokens", 512)
        self._is_local = "localhost" in config.get("base_url", "http://localhost:8000/v1")

    def classify(
        self,
        reason_text: str,
        step_action: str = "",
        step_obs: str = "",
        max_retries: int = 2,
    ) -> ErrorTypeResult:
        """
        Classify error type using LLM few-shot classification.

        Args:
            reason_text: The error reason from the locator (most important signal)
            step_action: The action the agent took at the error step
            step_obs: The observation/result at the error step

        Returns:
            ErrorTypeResult with error_type, confidence, and evidence
        """
        messages = [
            {"role": "system", "content": _CLASSIFIER_SYSTEM},
            {"role": "user", "content": _CLASSIFIER_USER_TEMPLATE.format(
                reason_text=reason_text[:600] if reason_text else "(none)",
                step_action=step_action[:400] if step_action else "(none)",
                step_obs=step_obs[:300] if step_obs else "(none)",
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
                data = _parse_classifier_json(raw)

                error_type = data.get("error_type", "")
                confidence = float(data.get("confidence", 0.0))
                evidence = data.get("evidence", "")
                reasoning = data.get("reasoning", "")

                if error_type in _CANONICAL_ERROR_TYPES and evidence:
                    return ErrorTypeResult(
                        error_type=error_type,
                        confidence=max(0.0, min(1.0, confidence)),
                        evidence=evidence,
                        reasoning=reasoning,
                    )

                if attempt < max_retries:
                    time.sleep(1)

            except Exception:
                if attempt < max_retries:
                    time.sleep(2)

        # Fallback: use reason text keywords (legacy behavior)
        return self._keyword_fallback(reason_text)

    def _keyword_fallback(self, reason_text: str) -> ErrorTypeResult:
        """Legacy keyword-based fallback when LLM fails."""
        r = reason_text.lower()
        if any(kw in r for kw in ["hallucin", "non-existent", "imagined", "fabricat"]):
            return ErrorTypeResult("overconfident_hallucination", 0.3,
                                   "[keyword fallback]", "keyword match")
        if any(kw in r for kw in ["did not read", "did not check", "without reading"]):
            return ErrorTypeResult("context_ignorance", 0.3,
                                   "[keyword fallback]", "keyword match")
        if any(kw in r for kw in ["wrong approach", "incorrect approach", "committed to"]):
            return ErrorTypeResult("early_commitment", 0.3,
                                   "[keyword fallback]", "keyword match")
        return ErrorTypeResult("early_commitment", 0.15,
                               "[fallback]", "no keyword match; defaulting to most common type")
