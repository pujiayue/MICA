"""Core skill data models for MIRCA skills evolution (adapted from SkillX core/skill.py)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from mirca.skills.gene_model import Gene

logger = logging.getLogger(__name__)

SkillType = Literal["functional", "pattern"]


@dataclass
class SkillMetadata:
    skill_type: SkillType = "functional"
    source_tasks: list[str] = field(default_factory=list)
    source_repo: str = ""          # e.g. "django", "sympy", "intercode", "tau_bench"
    source_benchmark: str = ""     # e.g. "swebench_lite", "intercode_bash", "tau_bench_airline"
    error_type_origin: str = ""     # formal-L1 mechanism cluster used for L2/L3 selection
    extraction_epoch: int = 1
    success_count: int = 0
    usage_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    modified_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "skill_type": self.skill_type,
            "source_tasks": self.source_tasks,
            "source_repo": self.source_repo,
            "source_benchmark": self.source_benchmark,
            "error_type_origin": self.error_type_origin,
            "extraction_epoch": self.extraction_epoch,
            "success_count": self.success_count,
            "usage_count": self.usage_count,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SkillMetadata":
        return cls(
            skill_type=data.get("skill_type", "functional"),
            source_tasks=data.get("source_tasks", []),
            source_repo=data.get("source_repo", ""),
            source_benchmark=data.get("source_benchmark", ""),
            error_type_origin=data.get("error_type_origin", ""),
            extraction_epoch=data.get("extraction_epoch", 1),
            success_count=data.get("success_count", 0),
            usage_count=data.get("usage_count", 0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            modified_at=data.get("modified_at"),
        )


@dataclass
class CodingSkill:
    """
    A reusable coding skill extracted from successful SWE-Bench trajectories.

    Fields mirror SkillX's 5-key schema, adapted for coding tasks:
      name        — short descriptive name (e.g., "locate_and_fix_regex_pattern")
      document    — when to use this skill, what problem it solves, preconditions
      content     — step-by-step procedure (pseudo-code / bullet steps)
      actions     — list of action types used (bash, file_edit, file_read, …)
      metadata    — provenance, epoch, usage stats
    """

    name: str
    document: str
    content: str
    actions: list[str]
    metadata: SkillMetadata = field(default_factory=SkillMetadata)
    gene: Optional[Gene] = field(default=None)
    gotchas: list[str] = field(default_factory=list)

    # internal: embedding vector (not serialized)
    _embedding: Optional[list[float]] = field(default=None, init=False, repr=False, compare=False)

    @property
    def source_repo(self) -> str:
        """Derived repo identifier. Uses metadata.source_repo if set; otherwise inferred."""
        if self.metadata.source_repo:
            return self.metadata.source_repo
        return _infer_repo_from_tasks(self.metadata.source_tasks)

    @property
    def success_rate(self) -> float:
        """Historical success rate based on recorded usage."""
        if self.metadata.usage_count <= 0:
            return 0.0
        return self.metadata.success_count / self.metadata.usage_count

    def get_embedding_text(self) -> str:
        parts = [self.name, self.document, self.content]
        if self.gotchas:
            parts.append("Gotchas: " + "; ".join(self.gotchas))
        return "\n".join(parts)

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "document": self.document,
            "content": self.content,
            "actions": self.actions,
            "metadata": self.metadata.to_dict(),
            "gotchas": self.gotchas,
        }
        if self.gene is not None:
            d["gene"] = self.gene.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "CodingSkill":
        meta = data.get("metadata", {})
        gene_data = data.get("gene")
        gene = Gene.from_dict(gene_data) if isinstance(gene_data, dict) else None
        return cls(
            name=data["name"],
            document=data.get("document", ""),
            content=data.get("content", ""),
            actions=data.get("actions", []),
            metadata=SkillMetadata.from_dict(meta) if isinstance(meta, dict) else SkillMetadata(),
            gene=gene,
            gotchas=data.get("gotchas", []),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "CodingSkill":
        return cls.from_dict(json.loads(s))

    def format_for_injection(self, avoid_only: bool = False) -> str:
        """Format skill for injection into Act Agent system prompt.

        If a Gene has been distilled for this skill, use the compact Gene format
        (~230 tokens) which provides higher control density than the full document.
        Falls back to heuristic Gene extraction from content, which is still more
        concise and control-dense than the original document+content format.

        Gene format (arXiv:2604.15097): keywords + summary + strategy + AVOID
        beats full Skill by 3pp on average; AVOID-only warnings are the highest
        signal element.

        Args:
            avoid_only: If True, only render AVOID bullets (E9b ablation experiment).
        """
        if self.gene is not None:
            return self.gene.format_for_injection(name=self.name, avoid_only=avoid_only)
        # Heuristic fallback: parse Gene from existing content
        heuristic_gene = Gene.parse_from_skill(self.name, self.document, self.content)
        result = heuristic_gene.format_for_injection(name=self.name, avoid_only=avoid_only)
        if self.gotchas:
            gotcha_lines = "\n".join(f"  - {g}" for g in self.gotchas)
            result = result + f"\n**Gotchas**:\n{gotcha_lines}"
        return result

    @staticmethod
    def _strip_developer_sections(content: str) -> str:
        """Remove ## MI insight and ## MI signal indicators sections from content.

        These sections are stored for research traceability but must not be sent
        to the Act Agent — they add ~400–600 chars per skill and can push long
        task prompts over the model's 32768-token context limit.
        """
        _DEV_HEADERS = ("## MI insight", "## MI signal indicators")
        lines = content.split("\n")
        out: list[str] = []
        skip = False
        for line in lines:
            stripped = line.strip()
            if any(stripped.startswith(h) for h in _DEV_HEADERS):
                skip = True
            elif stripped.startswith("## ") and skip:
                # a new top-level section ends the skipped block
                skip = False
            if not skip:
                out.append(line)
        return "\n".join(out).rstrip()


def _infer_repo_from_tasks(source_tasks: list[str]) -> str:
    """Infer repo name from SWE-bench task IDs like 'owner__package-number' → 'package'."""
    for task_id in source_tasks:
        # SWE-bench format: owner__repo-number
        if "__" in task_id:
            repo_part = task_id.split("__")[1]
            return repo_part.split("-")[0].lower()
    return ""


def infer_repo_from_query(query: str) -> str:
    """Detect repo name from a task description or task ID string.

    Checks common SWE-bench repo names as substrings/prefixes.
    Returns empty string if nothing matched.
    """
    q = query.lower()
    # Check for SWE-bench task_id prefix pattern (e.g. "owner__package-number")
    import re
    m = re.search(r"([a-z][a-z0-9_-]+)__[a-z][a-z0-9_-]+-\d+", q)
    if m:
        repo_part = m.group(0).split("__")[1]
        return repo_part.split("-")[0]
    # Fallback: check if any known repo name appears prominently
    _KNOWN_REPOS = (
        "django", "sympy", "matplotlib", "scikit", "sklearn",
        "pandas", "numpy", "pytest", "flask", "sqlalchemy",
        "astropy", "sphinx", "pylint", "requests", "celery",
    )
    for repo in _KNOWN_REPOS:
        if repo in q:
            return repo
    return ""


@dataclass
class SkillLibrary:
    """
    Container for all CodingSkills with persistence and merge logic.
    Mirrors SkillX SkillLibrary interface.
    """

    version: str = "1.0"
    skills: list[CodingSkill] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # ---- query -----------------------------------------------------------

    def get_by_name(self, name: str) -> Optional[CodingSkill]:
        for s in self.skills:
            if s.name == name:
                return s
        return None

    def get_all(self) -> list[CodingSkill]:
        return list(self.skills)

    # ---- mutation --------------------------------------------------------

    def add(self, skill: CodingSkill) -> None:
        existing = self.get_by_name(skill.name)
        if existing is None:
            self.skills.append(skill)
        else:
            idx = self.skills.index(existing)
            skill.metadata.modified_at = datetime.now(timezone.utc).isoformat()
            self.skills[idx] = skill

    def merge(self, new_skills: list[CodingSkill], epoch: int = 1) -> None:
        """Merge new skills into library (upsert by name)."""
        for skill in new_skills:
            skill.metadata.extraction_epoch = epoch
            skill.metadata.modified_at = datetime.now(timezone.utc).isoformat()
            self.add(skill)
        logger.info("Library now has %d skills after merge", len(self.skills))

    def remove(self, name: str) -> bool:
        before = len(self.skills)
        self.skills = [s for s in self.skills if s.name != name]
        return len(self.skills) < before

    # ---- persistence -----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "skills": [s.to_dict() for s in self.skills],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SkillLibrary":
        lib = cls(
            version=data.get("version", "1.0"),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )
        lib.skills = [CodingSkill.from_dict(s) for s in data.get("skills", [])]
        return lib

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("SkillLibrary saved: %d skills → %s", len(self.skills), path)

    @classmethod
    def load(cls, path: str | Path) -> "SkillLibrary":
        path = Path(path)
        if not path.exists():
            logger.warning("SkillLibrary file not found: %s — returning empty library", path)
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            data = {"skills": data}
        lib = cls.from_dict(data)
        logger.info("SkillLibrary loaded: %d skills from %s", len(lib.skills), path)
        return lib

    def __len__(self) -> int:
        return len(self.skills)

    def __repr__(self) -> str:
        return f"SkillLibrary(skills={len(self.skills)}, version={self.version})"
