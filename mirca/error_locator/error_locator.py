"""Error Locator Agent: analyzes a failed trajectory and proposes a critical failure step."""

import json
import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from mirca.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mirca.utils.logging import get_logger
from mirca.utils.prompt_loader import load_prompt

logger = get_logger("mirca.error_locator")

# Canonical error categories — LLM output is normalized to one of these.
ERROR_CATEGORIES = [
    "wrong_tool_call",    # called the wrong tool or used wrong arguments
    "missing_context",    # failed to gather necessary information first
    "hallucination",      # fabricated facts not present in the environment
    "incomplete_plan",    # plan too vague / missing required steps
    "wrong_file",         # operated on the wrong file / path
    "other",              # catch-all
]


@dataclass
class LocationResult:
    candidate_step_id: str        # UUID of the candidate step
    candidate_step_index: int     # 1-based step index (as seen in trajectory)
    confidence: float             # 0.0–1.0
    failure_hypothesis: str       # brief description of what went wrong
    error_category: str           # one of ERROR_CATEGORIES
    reasoning: str                # detailed reasoning


class ErrorLocatorAgent:
    """
    LLM-based agent that identifies the critical failure step in a trajectory.

    Uses §EL-MAIN-01 as the system prompt (role definition) for every call.
    For initial analysis, the user message is built from the raw trajectory.
    For retry rounds, §EL-RETRY-01 is prepended to the user message.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        import httpx
        self._client = OpenAI(
            api_key=config.get("api_key", "local-placeholder"),
            base_url=config.get("base_url"),
            http_client=httpx.Client(trust_env=False),
        )

    def analyze(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        previous_attempts: list[LocationResult] | None = None,
        replay_result: str | None = None,
    ) -> LocationResult:
        """Analyze a trajectory and return the most likely failure step."""
        if not steps:
            raise ValueError(f"Trajectory {meta.trajectory_id} has no steps to analyze.")

        if previous_attempts:
            user_msg = self._build_retry_prompt(
                meta, steps, previous_attempts, replay_result or ""
            )
        else:
            user_msg = self._build_initial_prompt(meta, steps)

        system_msg = load_prompt("§EL-MAIN-01")

        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=self.config.get("max_tokens", 2048),
            temperature=0.0,
        )

        raw = response.choices[0].message.content or "{}"
        data = self._extract_json(raw)
        result = self._parse_result(data, steps)

        is_valid, reason = self._validate_location_result(result, steps)
        if not is_valid:
            logger.warning(
                "LocationResult validation failed for trajectory %s: %s — returning best-effort result",
                meta.trajectory_id,
                reason,
            )

        return result

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    def _build_initial_prompt(
        self, meta: TrajectoryMeta, steps: list[TrajectoryStep]
    ) -> str:
        traj_text = self._format_trajectory(steps)
        return (
            f"Task description: {meta.task_description}\n\n"
            f"Trajectory ({len(steps)} steps):\n{traj_text}\n\n"
            f"This task FAILED. Identify the critical failure step.\n"
            f"Remember: output a step_index integer (1-based) for candidate_step_id."
        )

    def _build_retry_prompt(
        self,
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
        previous_attempts: list[LocationResult],
        replay_result: str,
    ) -> str:
        prev_step_idx = previous_attempts[-1].candidate_step_index
        attempts_summary = "\n".join(
            f"- Step {a.candidate_step_index}: {a.failure_hypothesis}"
            for a in previous_attempts
        )
        remaining = 10 - len(previous_attempts)

        # Build the excluded steps string for hard constraint injection
        excluded_indices = sorted({a.candidate_step_index for a in previous_attempts})
        excluded_steps = ", ".join(str(i) for i in excluded_indices) if excluded_indices else "none"

        retry_header = load_prompt(
            "§EL-RETRY-01",
            previous_step_id=str(prev_step_idx),
            replay_result=replay_result,
            previous_attempts_summary=attempts_summary,
            remaining_attempts=str(remaining),
            excluded_steps=excluded_steps,
        )
        traj_text = self._format_trajectory(steps)
        return (
            f"Task description: {meta.task_description}\n\n"
            f"{retry_header}\n\n"
            f"Full trajectory ({len(steps)} steps):\n{traj_text}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _format_trajectory(self, steps: list[TrajectoryStep]) -> str:
        lines = []
        for s in steps:
            obs_preview = (s.observation or "")[:150].replace("\n", " ")
            action_preview = (s.action_content or "")[:120]
            lines.append(
                f"Step {s.step_index} [{s.action_type}]: {action_preview}"
                + (f" → {obs_preview}" if obs_preview else "")
            )
        return "\n".join(lines)

    @staticmethod
    def _extract_json(raw: str) -> dict:
        """Robustly extract a JSON object from LLM output.

        Tries in order: direct parse, JSON in markdown block, first {...} found.
        """
        raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # markdown code block: ```json ... ``` or ``` ... ```
        match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # bare {...} anywhere in the string
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        logger.warning("Could not extract JSON from LLM response: %s", raw[:300])
        return {}

    @staticmethod
    def _validate_location_result(
        result: LocationResult,
        steps: list[TrajectoryStep],
    ) -> tuple[bool, str]:
        """Validate that the LLM's proposed step actually exists in this trajectory.

        Checks performed (mirrors AgentTracer v2's validate_diagnosis logic):
        1. candidate_step_id is non-empty
        2. candidate_step_id exists in the known step_id set
        3. candidate_step_index is within valid range [1, len(steps)]
        4. step_id and step_index are internally consistent

        Returns (is_valid, reason). Failures are logged as warnings by the
        caller; the LocationResult is still returned to preserve loop progress.
        """
        known_ids = {s.step_id for s in steps}
        n = len(steps)

        if not result.candidate_step_id:
            return False, "candidate_step_id is empty"

        if result.candidate_step_id not in known_ids:
            return False, (
                f"candidate_step_id '{result.candidate_step_id[:8]}' "
                f"does not exist in trajectory ({n} steps)"
            )

        if result.candidate_step_index < 1 or result.candidate_step_index > n:
            return False, (
                f"candidate_step_index {result.candidate_step_index} "
                f"is out of valid range [1, {n}]"
            )

        # Consistency: step_id and step_index must refer to the same step
        step_at_index = next(
            (s for s in steps if s.step_index == result.candidate_step_index), None
        )
        if step_at_index and step_at_index.step_id != result.candidate_step_id:
            return False, (
                f"step_index {result.candidate_step_index} maps to "
                f"step_id '{step_at_index.step_id[:8]}', "
                f"but result has step_id '{result.candidate_step_id[:8]}'"
            )

        return True, "ok"

    def _parse_result(
        self, data: dict, steps: list[TrajectoryStep]
    ) -> LocationResult:
        """Build a LocationResult from parsed LLM JSON, resolving step index → UUID."""
        # candidate_step_id in the LLM response is actually a step index integer
        try:
            candidate_index = int(data.get("candidate_step_id", 1))
        except (TypeError, ValueError):
            candidate_index = 1

        # Clamp to valid range
        candidate_index = max(1, min(candidate_index, len(steps)))

        matching_step = next(
            (s for s in steps if s.step_index == candidate_index),
            steps[candidate_index - 1] if steps else None,
        )

        raw_category = str(data.get("error_category", "other")).lower().strip()
        error_category = (
            raw_category if raw_category in ERROR_CATEGORIES else "other"
        )

        return LocationResult(
            candidate_step_id=matching_step.step_id if matching_step else "",
            candidate_step_index=candidate_index,
            confidence=float(data.get("confidence", 0.5)),
            failure_hypothesis=str(data.get("failure_hypothesis", "")),
            error_category=error_category,
            reasoning=str(data.get("reasoning", "")),
        )
