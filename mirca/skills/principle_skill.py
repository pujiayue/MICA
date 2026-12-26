"""Principle-level skills and step-wise injection utilities.

This module is intentionally lightweight: it can load principle libraries
generated from existing CodingSkill JSON files and exposes the same
``get_checklist_for_action()`` shape used by ``DualAgentRunner``'s older
SkillStepInjector.  That lets us plug principle-level skills into Act-only
step injection and CA-Rewind replay without changing the default behavior.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mirca.skills.embedding_service import make_embedding_service

logger = logging.getLogger(__name__)


@dataclass
class PrincipleSkill:
    """A state-triggered principle distilled from a document-style skill."""

    name: str
    principle: str
    failure_mode: str
    state_triggers: list[str] = field(default_factory=list)
    action_policy: str = ""
    anti_pattern: str = ""
    evidence_required: str = ""
    source_skill: str = ""
    source_tasks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "principle": self.principle,
            "failure_mode": self.failure_mode,
            "state_triggers": self.state_triggers,
            "action_policy": self.action_policy,
            "anti_pattern": self.anti_pattern,
            "evidence_required": self.evidence_required,
            "source_skill": self.source_skill,
            "source_tasks": self.source_tasks,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrincipleSkill":
        return cls(
            name=str(data["name"]),
            principle=str(data.get("principle", "")),
            failure_mode=str(data.get("failure_mode", "")),
            state_triggers=list(data.get("state_triggers", [])),
            action_policy=str(data.get("action_policy", "")),
            anti_pattern=str(data.get("anti_pattern", "")),
            evidence_required=str(data.get("evidence_required", "")),
            source_skill=str(data.get("source_skill", data.get("name", ""))),
            source_tasks=list(data.get("source_tasks", [])),
            metadata=dict(data.get("metadata", {})),
        )

    def embedding_text(self) -> str:
        return "\n".join(
            [
                self.name,
                self.principle,
                self.failure_mode,
                "Triggers: " + "; ".join(self.state_triggers),
                "Policy: " + self.action_policy,
                "Avoid: " + self.anti_pattern,
                "Evidence: " + self.evidence_required,
            ]
        )


@dataclass
class PrincipleLibrary:
    version: str = "0.1"
    source: str = ""
    skills: list[PrincipleSkill] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "PrincipleLibrary":
        data = json.loads(Path(path).read_text())
        skills = [PrincipleSkill.from_dict(x) for x in data.get("skills", [])]
        return cls(version=data.get("version", "0.1"), source=data.get("source", ""), skills=skills)

    def save(self, path: str | Path) -> None:
        out = {
            "version": self.version,
            "source": self.source,
            "skills": [s.to_dict() for s in self.skills],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


def _split_section(content: str, header: str) -> str:
    marker = f"## {header}"
    if marker not in content:
        return ""
    tail = content.split(marker, 1)[1]
    if "## " in tail:
        tail = tail.split("## ", 1)[0]
    return tail.strip()


def _first_sentence(text: str, fallback: str = "") -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return fallback
    parts = re.split(r"(?<=[.!?])\s+", text)
    return parts[0].strip() if parts else text


def principle_from_coding_skill(skill: dict[str, Any]) -> PrincipleSkill:
    """Heuristically convert a CodingSkill dict to a state-triggered principle.

    This is deterministic and cheap, intended for the first MIRCA prototype.
    A later version can replace this with an LLM converter.
    """
    name = str(skill.get("name", "unnamed_skill"))
    document = str(skill.get("document", ""))
    content = str(skill.get("content", ""))
    when = _split_section(content, "When to apply")
    steps = _split_section(content, "Steps")
    gotchas = skill.get("gotchas", []) or []
    metadata = skill.get("metadata", {}) if isinstance(skill.get("metadata"), dict) else {}

    triggers = []
    for line in when.splitlines():
        clean = re.sub(r"^[-*\d.\s]+", "", line).strip()
        if clean:
            triggers.append(clean[:180])
        if len(triggers) >= 4:
            break
    if not triggers:
        triggers = ["current step matches the skill's failure mode"]

    step_lines = []
    for line in steps.splitlines():
        clean = re.sub(r"^[-*\d.\s]+", "", line).strip()
        if clean:
            step_lines.append(clean)
        if len(step_lines) >= 3:
            break

    principle = _first_sentence(document, fallback=name.replace("_", " "))
    failure_mode = _first_sentence(
        document.split("MI analysis", 1)[-1] if "MI analysis" in document else document,
        fallback="The agent follows a plausible local pattern without validating it against the current task state.",
    )
    action_policy = " ".join(step_lines)[:500] if step_lines else principle
    anti_pattern = str(gotchas[0])[:300] if gotchas else "Do not apply the principle unless the current step trigger is present."
    evidence_required = (
        "Before acting, name the concrete file, test output, traceback, or call path "
        "that makes this principle applicable to the current step."
    )

    return PrincipleSkill(
        name=name,
        principle=principle,
        failure_mode=failure_mode,
        state_triggers=triggers,
        action_policy=action_policy,
        anti_pattern=anti_pattern,
        evidence_required=evidence_required,
        source_skill=name,
        source_tasks=list(metadata.get("source_tasks", [])),
        metadata={
            "source_metadata": metadata,
            "conversion": "heuristic_v1",
        },
    )


class PrincipleStepInjector:
    """Step-wise, state-triggered principle injector.

    The injector retrieves a small number of principle skills for each current
    action state and formats them as a short checklist.  It is intentionally
    conservative: each principle is injected at most once per task/rewind round.
    """

    def __init__(
        self,
        library_path: str,
        top_k: int = 1,
        threshold: float = 0.30,
        max_injections: int = 4,
        max_chars: int = 900,
    ):
        self.library = PrincipleLibrary.load(library_path)
        self._skills = self.library.skills
        self._top_k = top_k
        self._threshold = threshold
        self._max_injections = max_injections
        self._max_chars = max_chars
        self._injected_names: set[str] = set()
        self._injection_count = 0

        self._embed = make_embedding_service(mock=False)
        self._index = None
        if self._skills:
            try:
                from mirca.skills.embedding_service import FAISSIndex

                self._index = FAISSIndex(self._embed)
                self._index.build([s.embedding_text() for s in self._skills])
            except Exception as exc:  # pragma: no cover - depends on local model stack.
                logger.warning(
                    "PrincipleStepInjector: embedding index unavailable, using lexical retrieval: %s",
                    exc,
                )
                self._index = None
        logger.info(
            "PrincipleStepInjector: loaded %d principles from %s",
            len(self._skills),
            library_path,
        )

    @property
    def injected_names(self) -> list[str]:
        return sorted(self._injected_names)

    @property
    def injection_count(self) -> int:
        return self._injection_count

    def reset_for_task(self) -> None:
        self._injected_names.clear()
        self._injection_count = 0

    def _score_candidates(self, query: str) -> list[tuple[PrincipleSkill, float]]:
        if not self._skills:
            return []
        query_lower = query.lower()
        out: list[tuple[PrincipleSkill, float]] = []
        if self._index is not None:
            hits = self._index.search(query, top_k=min(len(self._skills), max(self._top_k * 4, 8)))
            candidates = [(self._skills[idx], cosine) for idx, cosine in hits if 0 <= idx < len(self._skills)]
        else:
            query_tokens = set(re.findall(r"[a-zA-Z_]{4,}", query_lower))
            candidates = []
            for skill in self._skills:
                skill_tokens = set(re.findall(r"[a-zA-Z_]{4,}", skill.embedding_text().lower()))
                overlap = len(query_tokens & skill_tokens)
                denom = max(1, min(len(query_tokens), len(skill_tokens)))
                candidates.append((skill, overlap / denom))

        for skill, cosine in candidates:
            trigger_bonus = 0.0
            for trigger in skill.state_triggers:
                tokens = [t for t in re.findall(r"[a-zA-Z_]{4,}", trigger.lower()) if t in query_lower]
                if tokens:
                    trigger_bonus = min(0.12, 0.03 * len(tokens))
                    break
            score = cosine + trigger_bonus
            if score >= self._threshold:
                out.append((skill, score))
        out.sort(key=lambda x: -x[1])
        return out[: self._top_k]

    def _format(self, skill: PrincipleSkill, score: float) -> str:
        trigger_text = "; ".join(skill.state_triggers[:2])
        text = (
            f"[Step-wise Principle: {skill.name} | score={score:.3f}]\n"
            f"Trigger check: {trigger_text}\n"
            f"Principle: {skill.principle}\n"
            f"Current-step policy: {skill.action_policy}\n"
            f"Required evidence before acting: {skill.evidence_required}\n"
            f"Avoid: {skill.anti_pattern}"
        )
        return text[: self._max_chars]

    def get_checklist_for_action(
        self,
        action_type: str,
        action_content: str,
        task_description: str,
    ) -> str | None:
        if self._injection_count >= self._max_injections:
            return None
        query = (
            f"Task:\n{task_description[:1200]}\n\n"
            f"Current action type: {action_type}\n"
            f"Current action content:\n{action_content[:800]}\n"
        )
        for skill, score in self._score_candidates(query):
            if skill.name in self._injected_names:
                continue
            self._injected_names.add(skill.name)
            self._injection_count += 1
            return self._format(skill, score)
        return None
