"""
SWE-Bench skill extractor: prompts an LLM to distil reusable coding skills
from a successful trajectory. Adapted from SkillX extraction/skill_extractor.py.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from .llm_client import LLMClient, MockLLMClient
from .skill_model import CodingSkill, SkillMetadata
from .trajectory_adapter import summarize_trajectory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert software engineer analysing agent trajectories from SWE-Bench and other benchmarks.
Your task: extract SPECIFIC, ACTIONABLE coding skills from a successful trajectory.

A "coding skill" is a strategy grounded in the SPECIFIC failure pattern observed — NOT a generic
debugging workflow. Skills like "reproduce the bug first" or "run the tests" are too generic and
must NOT be extracted.

Output a JSON array of skill objects. Each object must have exactly these keys:
  "name"     : short snake_case identifier that names the SPECIFIC fix pattern
                (e.g., "patch_django_expression_resolve_for_relabeled_columns")
  "document" : 1-3 sentences — WHEN to apply this skill, WHAT specific problem it addresses.
               Must mention the API, class, method, or error type involved.
  "content"  : numbered step-by-step procedure (plain text, no code blocks).
               Steps must be specific (name the class/method/module to inspect or change),
               not generic ("search for the bug", "run the tests").
  "actions"  : list of action types used (bash, file_read, file_edit, think, …)
  "gotchas"  : list of non-obvious constraints or traps (what would fool a generic approach
               here — e.g. "subscriptions table is append-only, must filter by max version",
               "field is named request_id in gateway but trace_id in billing service")

Rules:
- Extract 1 to 3 skills per trajectory. Do NOT over-extract.
- Each skill must name the SPECIFIC construct involved (class name, method name, error type,
  API behavior). Generic skills with no specific names are REJECTED.
- Skills must be transferable to SIMILAR bugs (same class of issue in similar codebases).
- Do NOT include literal file paths or issue numbers.
- Prefer precision over generality: a narrower skill that is reliably correct beats a broad skill.
- Output ONLY the JSON array, no extra text.
"""

_EXTRACTION_PROMPT = """\
Repository/benchmark context: {repo_context}

Analyse the following trajectory and extract specific, actionable coding skills.

{trajectory_summary}

Extract 1-3 skills as a JSON array. Each skill must name specific APIs, classes, or error patterns.
For each skill, specifically look for gotchas: what would a naive approach get wrong? What implicit constraint or naming inconsistency would cause the wrong fix?
"""


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class SWEBenchSkillExtractor:
    """
    Extracts CodingSkill objects from a list of trajectories via LLM.
    Supports both sync and async batch extraction.
    """

    def __init__(self, llm: LLMClient | MockLLMClient):
        self.llm = llm

    @staticmethod
    def _get_repo_context(traj: dict[str, Any]) -> str:
        """Derive a repo/benchmark context hint string from the trajectory."""
        task_id = traj.get("task_id", "")
        if "__" in task_id:
            # SWE-bench format: owner__repo-number
            repo = task_id.split("__")[1].split("-")[0]
            return f"SWE-Bench / repository: {repo}"
        benchmark = traj.get("benchmark", "")
        if benchmark:
            return f"Benchmark: {benchmark}"
        return "unknown benchmark"

    @staticmethod
    def _infer_source_repo(task_id: str) -> str:
        """Extract repo name from task_id for metadata tagging."""
        if "__" in task_id:
            return task_id.split("__")[1].split("-")[0].lower()
        return ""

    @staticmethod
    def _infer_source_benchmark(task_id: str, traj: dict[str, Any]) -> str:
        """Infer benchmark from task_id or trajectory metadata."""
        bm = traj.get("benchmark", "")
        if bm:
            return bm
        if "__" in task_id and "-" in task_id:
            return "swebench_lite"
        return ""

    def extract_one(
        self, traj: dict[str, Any], max_steps: int = 25
    ) -> list[CodingSkill]:
        """Extract skills from a single trajectory. Returns list (may be empty on failure)."""
        summary = summarize_trajectory(traj, max_steps=max_steps)
        repo_ctx = self._get_repo_context(traj)
        prompt = _EXTRACTION_PROMPT.format(
            repo_context=repo_ctx,
            trajectory_summary=summary,
        )

        raw = self.llm.extract_json(prompt, system=_SYSTEM_PROMPT)
        if raw is None:
            logger.warning("LLM returned no JSON for task %s", traj.get("task_id"))
            return []
        if not isinstance(raw, list):
            raw = [raw]

        task_id = traj.get("task_id", "")
        source_repo = self._infer_source_repo(task_id)
        source_benchmark = self._infer_source_benchmark(task_id, traj)

        skills = []
        for item in raw:
            if not isinstance(item, dict) or "name" not in item:
                continue
            try:
                skill = CodingSkill(
                    name=str(item["name"]).strip()[:80],
                    document=str(item.get("document", ""))[:500],
                    content=str(item.get("content", ""))[:1500],
                    actions=list(item.get("actions", [])),
                    metadata=SkillMetadata(
                        skill_type="functional",
                        source_tasks=[task_id],
                        source_repo=source_repo,
                        source_benchmark=source_benchmark,
                    ),
                    gotchas=list(item.get("gotchas", [])),
                )
                skills.append(skill)
            except Exception as e:
                logger.warning("Skipping malformed skill dict: %s", e)
        logger.info("Extracted %d skills from task %s", len(skills), task_id)
        return skills

    def extract_batch(
        self,
        trajectories: list[dict[str, Any]],
        max_steps: int = 25,
    ) -> list[CodingSkill]:
        """Synchronous batch extraction."""
        all_skills: list[CodingSkill] = []
        for traj in trajectories:
            skills = self.extract_one(traj, max_steps=max_steps)
            all_skills.extend(skills)
        return all_skills

    async def extract_batch_async(
        self,
        trajectories: list[dict[str, Any]],
        max_concurrent: int = 4,
        max_steps: int = 25,
    ) -> list[CodingSkill]:
        """
        Async batch extraction with concurrency limit.
        Wraps synchronous LLM calls in a thread pool to avoid blocking the event loop.
        """
        sem = asyncio.Semaphore(max_concurrent)
        loop = asyncio.get_event_loop()

        async def _extract_one_async(traj):
            async with sem:
                return await loop.run_in_executor(
                    None, self.extract_one, traj, max_steps
                )

        results = await asyncio.gather(*[_extract_one_async(t) for t in trajectories])
        all_skills: list[CodingSkill] = []
        for skills in results:
            all_skills.extend(skills)
        return all_skills
