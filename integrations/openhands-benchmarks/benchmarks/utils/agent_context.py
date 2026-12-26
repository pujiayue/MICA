"""Utilities for agent context and skills management."""

import os

from openhands.sdk.context import AgentContext
from openhands.sdk.context.skills import load_public_skills


def create_agent_context() -> AgentContext | None:
    """Load public skills and create agent context.

    Respects EXTENSIONS_REF environment variable when loading skills.
    """
    if os.getenv("OPENHANDS_DISABLE_AGENT_SKILLS", "").lower() in {
        "1",
        "true",
        "yes",
    }:
        return None
    skills = load_public_skills()
    return AgentContext(skills=skills) if skills else None
