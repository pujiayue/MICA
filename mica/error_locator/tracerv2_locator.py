"""
TracerV2Locator — failure attribution adapter using AgentTracer-v2 methodology.

Converts MICA TrajectoryStep list into the tracerv2 history format, calls an
LLM to identify the single most critical mistake (Who & When), and returns a
clean (mistake_step_index, mistake_reason) result.

Reference: AgentTracer-v2, arXiv:2604.06132
Original inference code is expected at a user-supplied TracerV2 checkout.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import OpenAI

from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mica.utils.logging import get_logger

logger = get_logger("mica.tracerv2_locator")


@dataclass
class TracerAttribution:
    mistake_step_index: int       # 1-based step index
    mistake_step_id: str          # UUID resolved from step index
    mistake_reason: str           # concise explanation of what went wrong and why
    mistake_agent: str            # agent name (always "act_agent" in single-agent MICA)
    raw_output: str | None = None # raw LLM text if parse fails


SYSTEM_PROMPT = (
    "You are an analysis assistant specializing in auditing agent execution trajectories.\n"
    "You will be given the full execution history (all steps) for a single task, including "
    "agent names, roles, and their messages.\n\n"
    "Your goal is to identify the **single most critical mistake** that caused the task to fail "
    "or deviate from the correct solution.\n\n"
    "Carefully read the entire history and then output a JSON object with exactly these fields:\n"
    '- "mistake_agent": (string) the name of the agent who made the key mistake.\n'
    '- "mistake_step": (integer) the step index where this mistake occurred.\n'
    '- "mistake_reason": (string) a concise but specific explanation of what the mistake was '
    "and why it led to failure. Mention the exact action, file, or command involved.\n\n"
    "The JSON must be strictly valid and must not contain any additional keys or natural "
    "language outside the JSON."
)


def _format_history(
    steps: list[TrajectoryStep],
    max_chars: int = 60000,
) -> str:
    """Format every step while keeping max-500 trajectories inside context.

    AgentTracer needs the global Who&When structure, so dropping a middle slice
    would make many real step IDs impossible to select.  Instead, dynamically
    reduce the action/observation excerpt per step and preserve all step
    headers.  The final hard cap only protects against unusually long tool/type
    metadata.
    """
    if not steps:
        return ""
    per_step = max(80, max_chars // len(steps))
    fixed_overhead = 78
    payload_budget = max(30, per_step - fixed_overhead)
    action_budget = max(20, int(payload_budget * 0.67))
    observation_budget = max(10, payload_budget - action_budget)
    blocks = []
    for s in steps:
        action_text = (s.action_content or "").strip()[:action_budget]
        obs_text = (s.observation or "").strip()[:observation_budget]
        block = (
            f"[step {s.step_index}] role=assistant name=act_agent\n"
            f"action_type: {s.action_type}\n"
            f"content:\n{action_text}"
        )
        if obs_text:
            block += f"\nobservation:\n{obs_text}"
        blocks.append(block)
    # The estimate can exceed max_chars slightly because action_type/header
    # lengths vary, but retaining every step header is more important than a
    # blind tail cut.  For max-500 traces the bounded excerpts stay well below
    # the 32K-token serving limit.
    return "\n\n".join(blocks)


def _parse_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    # Strip <think>...</think> block if present
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[-1].strip()

    # Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Markdown code fence
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Bare {...}
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    return {}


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


class TracerV2Locator:
    """
    Single-pass LLM-based failure attribution following the AgentTracer-v2 Who&When protocol.

    Replaces the keyword-heuristic _preliminary_locate in CriticalAgent with a proper
    LLM analysis that produces a specific mistake_reason used to drive CA feedback.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self._client = OpenAI(
            api_key=config.get("api_key", "token-mica"),
            base_url=config.get("base_url"),
            http_client=httpx.Client(trust_env=False),
        )

    def locate(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        max_retries: int = 3,
    ) -> TracerAttribution:
        """Run Who&When attribution on a failed trajectory.

        Returns a TracerAttribution with mistake_step_index + mistake_reason.
        Falls back to the last step if attribution fails after retries.
        """
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps.")

        history_text = _format_history(
            steps,
            max_chars=int(self.config.get("max_prompt_chars", 60000)),
        )
        user_content = (
            f"Task: {meta.task_description}\n\n"
            f"Full execution history:\n\n{history_text}\n\n"
            "Return ONLY the JSON object described in the system instructions."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        model = self.config.get("model", "Qwen/Qwen3-30B-A3B")
        extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        last_raw = ""

        for attempt in range(1, max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=self.config.get("max_tokens", 1024),
                    temperature=0.0,
                    reasoning_effort=str(
                        self.config.get("reasoning_effort", "low")
                    ),
                    response_format={"type": "json_object"},
                    **extra,
                )
                raw = _message_text(resp.choices[0].message)
                if raw:
                    last_raw = raw
                data = _parse_json(raw)

                step_idx = data.get("mistake_step")
                reason = data.get("mistake_reason", "")
                agent = data.get("mistake_agent", "act_agent")

                if step_idx is not None and reason:
                    step_idx = int(step_idx)
                    # Resolve against actual step_index values.  Imported
                    # trajectories are not guaranteed to start at 1 or be
                    # contiguous after filtering.
                    min_idx = min(s.step_index for s in steps)
                    max_idx = max(s.step_index for s in steps)
                    step_idx = max(min_idx, min(step_idx, max_idx))
                    target = min(
                        steps, key=lambda s: abs(s.step_index - step_idx)
                    )
                    step_idx = target.step_index
                    logger.info(
                        "TracerV2 attribution: task=%s step=%d reason=%s",
                        meta.task_id, step_idx, reason[:80],
                    )
                    return TracerAttribution(
                        mistake_step_index=step_idx,
                        mistake_step_id=target.step_id,
                        mistake_reason=reason,
                        mistake_agent=str(agent),
                        raw_output=raw,
                    )

                if attempt < max_retries:
                    logger.warning(
                        "TracerV2 attempt %d/%d returned incomplete JSON, retrying",
                        attempt, max_retries,
                    )
                    time.sleep(1)

            except Exception as exc:
                logger.warning(
                    "TracerV2 attempt %d/%d failed: %s", attempt, max_retries, exc
                )
                if attempt < max_retries:
                    time.sleep(2)

        # Fallback: last step
        fallback = steps[-1]
        logger.warning(
            "TracerV2 attribution failed for %s after %d attempts; using last step as fallback",
            meta.trajectory_id, max_retries,
        )
        return TracerAttribution(
            mistake_step_index=fallback.step_index,
            mistake_step_id=fallback.step_id,
            mistake_reason="Attribution failed; likely error in final step.",
            mistake_agent="act_agent",
            raw_output=last_raw or None,
        )
