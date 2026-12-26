"""
Injects retrieved skills into the Act Agent's system prompt context.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from .skill_model import CodingSkill

if TYPE_CHECKING:
    from .skill_retriever import ScoredSkill

logger = logging.getLogger(__name__)

_SKILLS_HEADER = """\
## Relevant Coding Skills
The following skills have been retrieved from past successful experiences.
Apply them where appropriate during your task:

"""

_SKILLS_HINT_HEADER = """\
## Possibly Relevant Skill Hint
The following skill is a partial match and may or may not apply to your task.
Use your own judgment about whether it is helpful:

"""

_SKILLS_FOOTER = """
---
Use the skills above as guidance, but always adapt to the specific context of your task.
"""

# Union type accepted by inject() and format_skills()
_SkillInput = Union[CodingSkill, "ScoredSkill"]


class SkillInjector:
    """
    Prepends retrieved skills to the system prompt of the Act Agent.
    Keeps injection length bounded to avoid context overflow.

    Accepts both plain CodingSkill lists and ScoredSkill lists (from
    SkillRetriever.retrieve_dynamic).  When ScoredSkill objects are
    provided, low-confidence items use a softer header to signal their
    lower certainty.
    """

    def __init__(self, max_chars: int = 1500):
        self.max_chars = max_chars

    @staticmethod
    def _unwrap(item: _SkillInput) -> tuple[CodingSkill, str]:
        """Return (skill, tier) for both CodingSkill and ScoredSkill inputs."""
        # avoid importing ScoredSkill at class definition time (circular)
        if hasattr(item, "skill") and hasattr(item, "tier"):
            return item.skill, item.tier  # ScoredSkill
        return item, "high"  # plain CodingSkill

    def format_skills(self, skills: list[_SkillInput], avoid_only: bool = False) -> str:
        """Build the skill block string, capping skill content to max_chars total.

        Handles mixed tiers: if the first item is low-confidence, use the hint
        header; otherwise use the standard header.

        Args:
            avoid_only: If True, only render AVOID bullets per skill (ablation mode).
        """
        if not skills:
            return ""

        _, first_tier = self._unwrap(skills[0])
        header = _SKILLS_HINT_HEADER if first_tier == "low" else _SKILLS_HEADER

        overhead = len(header) + len(_SKILLS_FOOTER)
        budget = max(0, self.max_chars - overhead)

        parts = [header]
        used = 0
        for item in skills:
            if used >= budget:
                break
            skill, _ = self._unwrap(item)
            block = skill.format_for_injection(avoid_only=avoid_only)
            if not block:
                continue
            block_with_sep = f"{block}\n\n"
            allowed = budget - used
            if len(block_with_sep) > allowed:
                block_with_sep = block_with_sep[:allowed]
            parts.append(block_with_sep)
            used += len(block_with_sep)
        parts.append(_SKILLS_FOOTER)
        return "".join(parts)

    def inject(
        self,
        system_prompt: str,
        skills: list[_SkillInput],
        position: str = "prepend",
        avoid_only: bool = False,
    ) -> str:
        """
        Return system_prompt with skill block inserted.

        Args:
            system_prompt: original system prompt text
            skills: retrieved CodingSkill objects
            avoid_only: If True, only inject AVOID bullets (ablation mode).
            position: "prepend" (before system prompt) or "append" (after)
        """
        if not skills:
            return system_prompt
        skill_block = self.format_skills(skills, avoid_only=avoid_only)
        if position == "prepend":
            return skill_block + system_prompt
        return system_prompt + "\n\n" + skill_block

    def inject_genes(
        self,
        system_prompt: str,
        gene_block: str,
        position: str = "prepend",
    ) -> str:
        """
        Inject a GEP gene block into the system prompt.

        Args:
            system_prompt: original system prompt
            gene_block: formatted gene block from GEPRuntime.format_for_injection()
            position: "prepend" or "append"

        This is the compact-format alternative to inject(): gene blocks are
        ~750 chars (3 genes × 250 chars) vs ~1500 chars for full skills.
        """
        if not gene_block:
            return system_prompt
        if position == "prepend":
            return gene_block + "\n\n" + system_prompt
        return system_prompt + "\n\n" + gene_block

    def build_task_context(
        self,
        task_description: str,
        skills: list[CodingSkill],
        base_system_prompt: Optional[str] = None,
    ) -> dict[str, str]:
        """
        Build the full context dict for Act Agent initialisation.

        Returns:
            {
                "system": augmented system prompt,
                "task": task description,
                "skills_injected": number of skills formatted,
            }
        """
        base = base_system_prompt or (
            "You are a software engineering assistant solving a bug in a GitHub repository. "
            "You have access to bash, file_read, and file_edit tools."
        )
        augmented = self.inject(base, skills)
        logger.info(
            "SkillInjector: injected %d skills (%d chars added)",
            len(skills),
            len(augmented) - len(base),
        )
        return {
            "system": augmented,
            "task": task_description,
            "skills_injected": str(len(skills)),
        }
