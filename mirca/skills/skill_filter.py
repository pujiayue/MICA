"""
Two-stage LLM quality filter for extracted skills.
Adapted from SkillX filtering/pipeline.py and filtering/general_filter.py.

Stage 1 (fast): rule-based checks (name length, content length, etc.)
Stage 2 (LLM): ask LLM to judge generality and correctness.
"""

from __future__ import annotations

import logging
from typing import Any

from .llm_client import LLMClient, MockLLMClient
from .skill_model import CodingSkill

logger = logging.getLogger(__name__)

_FILTER_SYSTEM = """\
You are a quality reviewer for coding skills extracted from agent trajectories.
Given a skill, decide whether it should be KEPT or REJECTED.

Keep a skill if it is:
  - Genuinely reusable (not specific to one bug/file)
  - Clear and actionable (not vague platitudes)
  - Relevant to software debugging/fixing tasks

Reject if:
  - Too specific to a single repository/file/variable
  - Content is empty or trivial ("look at the code and fix it")
  - Duplicate of very common knowledge (e.g., "read the error message")

Respond with JSON: {"keep": true/false, "reason": "short justification"}
"""

_FILTER_PROMPT = """\
Skill to evaluate:
  Name: {name}
  When to apply: {document}
  Steps:
{content}

Should this skill be kept? Respond with JSON only.
"""

# ---- rule-based thresholds ------------------------------------------------
_MIN_NAME_LEN = 5
_MIN_CONTENT_LEN = 30
_MIN_DOC_LEN = 10
_MIN_STEPS = 2   # content must have at least 2 numbered lines or sentences


class SkillFilter:
    """
    Two-stage filter: fast rule check → LLM quality check.
    Mirrors SkillX TwoStageFilterPipeline but simplified for coding skills.
    """

    def __init__(
        self,
        llm: LLMClient | MockLLMClient,
        use_llm_stage: bool = True,
    ):
        self.llm = llm
        self.use_llm_stage = use_llm_stage

    # ---- stage 1: rule-based ----------------------------------------------

    def _rule_check(self, skill: CodingSkill) -> tuple[bool, str]:
        if len(skill.name) < _MIN_NAME_LEN:
            return False, "name too short"
        if len(skill.document) < _MIN_DOC_LEN:
            return False, "document too short"
        if len(skill.content) < _MIN_CONTENT_LEN:
            return False, "content too short"
        # count meaningful lines in content
        lines = [l.strip() for l in skill.content.splitlines() if l.strip()]
        if len(lines) < _MIN_STEPS:
            return False, "fewer than 2 steps"
        return True, "ok"

    # ---- stage 2: LLM check -----------------------------------------------

    def _llm_check(self, skill: CodingSkill) -> tuple[bool, str]:
        content_preview = "\n".join(
            f"  {l}" for l in skill.content.splitlines()[:20]
        )
        prompt = _FILTER_PROMPT.format(
            name=skill.name,
            document=skill.document[:300],
            content=content_preview,
        )
        result = self.llm.extract_json(prompt, system=_FILTER_SYSTEM)
        if result is None or not isinstance(result, dict):
            return True, "llm_parse_failed (keeping)"
        keep = bool(result.get("keep", True))
        reason = str(result.get("reason", ""))
        return keep, reason

    # ---- public API --------------------------------------------------------

    def filter_one(self, skill: CodingSkill) -> tuple[bool, str]:
        """Returns (keep, reason)."""
        ok, reason = self._rule_check(skill)
        if not ok:
            logger.debug("Rule rejected '%s': %s", skill.name, reason)
            return False, f"rule: {reason}"
        if self.use_llm_stage:
            ok, reason = self._llm_check(skill)
            if not ok:
                logger.debug("LLM rejected '%s': %s", skill.name, reason)
                return False, f"llm: {reason}"
        return True, "ok"

    def filter_batch(
        self, skills: list[CodingSkill]
    ) -> list[CodingSkill]:
        """Return only skills that pass both stages."""
        kept = []
        for skill in skills:
            ok, reason = self.filter_one(skill)
            if ok:
                kept.append(skill)
            else:
                logger.info("Filtered out skill '%s' (%s)", skill.name, reason)
        logger.info("Filter: %d/%d skills kept", len(kept), len(skills))
        return kept
