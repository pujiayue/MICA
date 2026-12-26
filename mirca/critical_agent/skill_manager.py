"""Skills library manager: NOPE / UPDATE / ADD logic."""

import fcntl
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Literal

from mirca.utils.logging import get_logger

logger = get_logger("mirca.skill_manager")

SkillDecision = Literal["NOPE", "UPDATE", "ADD"]


def _serialized_mutation(method):
    """Serialize and refresh shared skill-library mutations across GPU lanes."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._exclusive_mutation():
            return method(self, *args, **kwargs)
    return wrapped


@dataclass
class Skill:
    skill_id: str
    name: str
    version: str
    applicable_error_types: list[str]
    analysis_procedure: str
    tool_calls: list[str]
    success_criteria: str
    description: str = ""
    example: str = ""
    paper_references: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    gotchas: list[str] = field(default_factory=list)
    trigger_keywords: list[str] = field(default_factory=list)
    usage_count: int = 0
    success_count: int = 0
    source_cases: list[dict] = field(default_factory=list)
    provenance_status: str = "native"

    @classmethod
    def from_dict(cls, data: dict) -> "Skill":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "version": self.version,
            "applicable_error_types": self.applicable_error_types,
            "analysis_procedure": self.analysis_procedure,
            "tool_calls": self.tool_calls,
            "success_criteria": self.success_criteria,
            "description": self.description,
            "example": self.example,
            "paper_references": self.paper_references,
            "history": self.history,
            "gotchas": self.gotchas,
            "trigger_keywords": self.trigger_keywords,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "source_cases": self.source_cases,
            "provenance_status": self.provenance_status,
        }


@dataclass
class SkillCheckResult:
    decision: SkillDecision
    applicable_skill_id: str | None
    reasoning: str
    adaptation_needed: str = ""


class SkillManager:
    """
    Manages the skills library.

    Skills are stored as JSON files in `skills/{skill_id}/skill.json`
    plus a human-readable `description.md`.
    The `skills_index.md` is kept in sync for progressive disclosure.
    """

    def __init__(self, skills_dir: str = "skills"):
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, Skill] = {}
        self._mutation_lock_path = self.skills_dir / ".skill_manager.lock"
        # A second training lane may be writing a skill while this one starts.
        # Read the initial library under the same lock used for mutations.
        with self._exclusive_mutation():
            pass

    def _load_all(self) -> None:
        self._skills.clear()
        for skill_dir in self.skills_dir.iterdir():
            if skill_dir.is_dir():
                json_file = skill_dir / "skill.json"
                if json_file.exists():
                    with open(json_file, encoding="utf-8") as f:
                        data = json.load(f)
                    skill = Skill.from_dict(data)
                    self._skills[skill.skill_id] = skill
        logger.info("Loaded %d skills from %s", len(self._skills), self.skills_dir)

    @contextmanager
    def _exclusive_mutation(self):
        with self._mutation_lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            self._load_all()
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def get_index_content(self, level: int = 1) -> str:
        """Progressive disclosure: level 1 = id + applicable_types + has_script."""
        lines = ["# Skills Index\n"]
        for skill in self._skills.values():
            script_path = self.skills_dir / skill.skill_id / "script.py"
            has_script = script_path.exists()
            if level == 1:
                lines.append(
                    f"- **{skill.skill_id}** ({skill.name}): "
                    f"applies to {skill.applicable_error_types} "
                    f"| has_script={has_script}"
                )
            else:
                lines.append(f"- **{skill.skill_id}**: {skill.description}")
        return "\n".join(lines)

    def get_skill(self, skill_id: str) -> Skill | None:
        return self._skills.get(skill_id)

    def list_skills(self) -> list[Skill]:
        """Return a stable snapshot for read-only frozen retrieval."""
        return [self._skills[key] for key in sorted(self._skills)]

    def covers_error_type(self, error_type: str) -> bool:
        """Return True if any existing skill lists error_type in applicable_error_types."""
        et = error_type.lower()
        return any(
            et in {t.lower() for t in skill.applicable_error_types}
            for skill in self._skills.values()
        )

    @_serialized_mutation
    def nope(
        self,
        skill_id: str,
        new_observation: str,
        source_case: dict[str, Any] | None = None,
    ) -> None:
        """Record a new observation for an existing skill (minor update)."""
        skill = self._skills.get(skill_id)
        if skill is None:
            logger.warning("Skill %s not found for NOPE update", skill_id)
            return
        history_entry = {
            "date": datetime.now(timezone.utc).isoformat(),
            "type": "NOPE",
            "observation": new_observation,
        }
        if source_case:
            history_entry["source_case"] = source_case
        skill.history.append(history_entry)
        self._record_source_case(skill, source_case)
        self._save_skill(skill)
        logger.info("NOPE: recorded new observation for skill %s", skill_id)

    @_serialized_mutation
    def update(self, skill_id: str, updated_description: str,
               updated_success_criteria: str | None = None,
               change_summary: str = "",
               source_case: dict[str, Any] | None = None) -> None:
        """Significantly update a skill's procedure or criteria."""
        skill = self._skills.get(skill_id)
        if skill is None:
            logger.warning("Skill %s not found for UPDATE", skill_id)
            return
        old_version = skill.version
        previous = self.skills_dir / skill_id / "versions"
        previous.mkdir(exist_ok=True)
        snapshot=previous / (old_version+".json")
        if not snapshot.exists():
            with snapshot.open("x") as file:
                json.dump(skill.to_dict(),file,indent=2,ensure_ascii=False)
        parts = skill.version.split(".")
        skill.version = f"{parts[0]}.{int(parts[1]) + 1}"
        skill.description = updated_description
        skill.analysis_procedure = updated_description
        if updated_success_criteria:
            skill.success_criteria = updated_success_criteria
        history_entry = {
            "date": datetime.now(timezone.utc).isoformat(),
            "type": "UPDATE",
            "from_version": old_version,
            "to_version": skill.version,
            "change_summary": change_summary,
        }
        if source_case:
            history_entry["source_case"] = source_case
        skill.history.append(history_entry)
        self._record_source_case(skill, source_case)
        self._save_skill(skill)
        self._update_index()
        logger.info("UPDATE: skill %s → v%s", skill_id, skill.version)

    @_serialized_mutation
    def add(
        self,
        skill_data: dict[str, Any],
        source_case: dict[str, Any] | None = None,
    ) -> Skill:
        """Add a completely new skill to the library."""
        skill_id = f"skill_{len(self._skills) + 1:03d}_{skill_data.get('skill_name', 'new')}"
        skill = Skill(
            skill_id=skill_id,
            name=skill_data.get("skill_name", skill_id),
            version="1.0",
            applicable_error_types=skill_data.get("applicable_error_types", []),
            analysis_procedure=skill_data.get("analysis_procedure", ""),
            tool_calls=skill_data.get("tool_calls", []),
            success_criteria=skill_data.get("success_criteria", ""),
            description=skill_data.get("analysis_procedure", ""),
            example=skill_data.get("example", ""),
            paper_references=skill_data.get("paper_references", []),
            trigger_keywords=skill_data.get("trigger_keywords", []),
            gotchas=skill_data.get("gotchas", []),
            source_cases=[source_case] if source_case else [],
            provenance_status="native" if source_case else "missing",
            history=[{
                "date": datetime.now(timezone.utc).isoformat(),
                "type": "ADD",
                "change_summary": "Initial creation",
                **({"source_case": source_case} if source_case else {}),
            }],
        )
        self._skills[skill_id] = skill
        self._save_skill(skill)
        self._update_index()
        logger.info("ADD: new skill %s created", skill_id)
        return skill

    @_serialized_mutation
    def add_with_id(
        self,
        skill_id: str,
        skill_data: dict[str, Any],
        source_case: dict[str, Any] | None = None,
    ) -> Skill:
        """Add a new skill with a caller-specified fixed skill_id.

        Used for well-known system skills (e.g., the feedback summary skill) that
        must be retrievable by a stable ID across runs.  If the ID already exists,
        returns the existing skill unchanged.
        """
        if skill_id in self._skills:
            return self._skills[skill_id]
        skill = Skill(
            skill_id=skill_id,
            name=skill_data.get("skill_name", skill_id),
            version="1.0",
            applicable_error_types=skill_data.get("applicable_error_types", []),
            analysis_procedure=skill_data.get("analysis_procedure", ""),
            tool_calls=skill_data.get("tool_calls", []),
            success_criteria=skill_data.get("success_criteria", ""),
            description=skill_data.get("description", skill_data.get("analysis_procedure", "")),
            example=skill_data.get("example", ""),
            paper_references=skill_data.get("paper_references", []),
            trigger_keywords=skill_data.get("trigger_keywords", []),
            gotchas=skill_data.get("gotchas", []),
            source_cases=[source_case] if source_case else [],
            provenance_status=(
                "native" if source_case else "system_fixed_id"
            ),
            history=[{
                "date": datetime.now(timezone.utc).isoformat(),
                "type": "ADD",
                "change_summary": "Initial creation (fixed-id)",
                **({"source_case": source_case} if source_case else {}),
            }],
        )
        self._skills[skill_id] = skill
        self._save_skill(skill)
        self._update_index()
        logger.info("ADD (fixed-id): new skill %s created", skill_id)
        return skill

    @staticmethod
    def _record_source_case(
        skill: Skill,
        source_case: dict[str, Any] | None,
    ) -> None:
        """Attach auditable training evidence without duplicating one event."""
        if not source_case:
            return
        identity = (
            source_case.get("task_id"),
            source_case.get("source_trajectory_sha256"),
            source_case.get("training_event"),
        )
        existing = {
            (
                row.get("task_id"),
                row.get("source_trajectory_sha256"),
                row.get("training_event"),
            )
            for row in skill.source_cases
        }
        if identity not in existing:
            skill.source_cases.append(source_case)
        skill.provenance_status = "native"

    @_serialized_mutation
    def record_usage(self, skill_id: str, success: bool) -> None:
        """Record a usage event for a skill, updating counts and appending to usage_log.jsonl."""
        skill = self._skills.get(skill_id)
        if skill is None:
            logger.warning("record_usage: skill %s not found", skill_id)
            return
        skill.usage_count += 1
        if success:
            skill.success_count += 1
        self._save_skill(skill)
        self._append_usage_log(skill_id, success)
        logger.info(
            "record_usage: skill=%s success=%s usage=%d success=%d",
            skill_id, success, skill.usage_count, skill.success_count,
        )

    def _append_usage_log(self, skill_id: str, success: bool) -> None:
        """Append one JSON line to skills_dir/usage_log.jsonl."""
        log_path = self.skills_dir / "usage_log.jsonl"
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "skill_id": skill_id,
            "success": success,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_analytics(self) -> list[dict]:
        """Return per-skill usage analytics sorted by usage_count descending."""
        rows = []
        for skill in self._skills.values():
            rate = (skill.success_count / skill.usage_count) if skill.usage_count > 0 else 0.0
            rows.append({
                "skill_id": skill.skill_id,
                "name": skill.name,
                "usage_count": skill.usage_count,
                "success_count": skill.success_count,
                "success_rate": round(rate, 4),
            })
        rows.sort(key=lambda r: r["usage_count"], reverse=True)
        return rows

    def _save_skill(self, skill: Skill) -> None:
        skill_dir = self.skills_dir / skill.skill_id
        skill_dir.mkdir(parents=True, exist_ok=True)
        json_path = skill_dir / "skill.json"
        json_tmp = skill_dir / f".skill.json.tmp.{os.getpid()}"
        with open(json_tmp, "w", encoding="utf-8") as f:
            json.dump(skill.to_dict(), f, indent=2, ensure_ascii=False)
        json_tmp.replace(json_path)
        description_path = skill_dir / "description.md"
        description_tmp = skill_dir / f".description.md.tmp.{os.getpid()}"
        with open(description_tmp, "w", encoding="utf-8") as f:
            f.write(f"# {skill.name} (v{skill.version})\n\n")
            f.write(f"**Applicable error types**: {skill.applicable_error_types}\n\n")
            if skill.trigger_keywords:
                f.write(f"## Trigger Keywords\n\n")
                for kw in skill.trigger_keywords:
                    f.write(f"- {kw}\n")
                f.write("\n")
            if skill.gotchas:
                f.write(f"## Gotchas\n\n")
                for g in skill.gotchas:
                    f.write(f"- {g}\n")
                f.write("\n")
            f.write(f"## Analysis Procedure\n\n{skill.analysis_procedure}\n\n")
            f.write(f"## Tool Calls\n\n{', '.join(skill.tool_calls)}\n\n")
            f.write(f"## Success Criteria\n\n{skill.success_criteria}\n\n")
            if skill.paper_references:
                f.write(f"## References\n\n")
                for ref in skill.paper_references:
                    f.write(f"- {ref}\n")
        description_tmp.replace(description_path)

    def _update_index(self) -> None:
        index_path = self.skills_dir / "skills_index.md"
        temporary = self.skills_dir / f".skills_index.md.tmp.{os.getpid()}"
        with open(temporary, "w", encoding="utf-8") as f:
            f.write("# Skills Index\n\n")
            f.write("*Progressive disclosure: this file shows skill_id, applicable scenarios, "
                    "trigger keywords, gotchas count, usage stats, and whether a vLLM-Hook "
                    "script is available.*\n\n")
            for skill in self._skills.values():
                script_path = self.skills_dir / skill.skill_id / "script.py"
                has_script = script_path.exists()
                gotcha_count = len(skill.gotchas)
                first_gotcha = (skill.gotchas[0][:80] if skill.gotchas else "(none)")
                trigger_str = (", ".join(skill.trigger_keywords)
                               if skill.trigger_keywords else "(none)")
                f.write(
                    f"## {skill.skill_id}: {skill.name} (v{skill.version})\n"
                    f"- **Applies to**: {', '.join(skill.applicable_error_types)}\n"
                    f"- **Trigger keywords**: {trigger_str}\n"
                    f"- **Gotchas**: {gotcha_count} recorded | first: {first_gotcha}\n"
                    f"- **Usage**: {skill.usage_count} uses, {skill.success_count} successes\n"
                    f"- **Has vLLM script**: {has_script}\n\n"
                )
        temporary.replace(index_path)
