"""Frozen pre-case L3 v2 injection with evidence-gated optional lessons."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class VEPBundle:
    case_id: str
    instructions: str
    experience_names: tuple[str, ...]
    source_task_ids: tuple[str, ...]
    selection_scores: dict[str, int]
    matched_triggers: dict[str, tuple[str, ...]]


class VEPCampaignInjector:
    """Always inject one compact common lesson, plus at most one supported rule.

    The optional rule needs explicit evidence in the issue text.  Repository
    identity and generic word overlap never contribute to the score.
    """

    def __init__(self, library_path: Path, manifest_path: Path, *, max_chars: int = 1300):
        library_path = Path(library_path)
        manifest_path = Path(manifest_path)
        library = json.loads(library_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        if not (library.get("schema_version") == 2
                and library.get("algorithm") == "full_diagnosis_mechanism_compression_v2"
                and manifest.get("frozen") is True
                and manifest.get("library_sha256") == hashlib.sha256(library_path.read_bytes()).hexdigest()):
            raise ValueError("L3 v2 library or frozen manifest mismatch")
        skills = list(library.get("skills") or [])
        by_name = {s["name"]: s for s in skills}
        if len(skills) != len(by_name) or "l3v2_common" not in by_name:
            raise ValueError("L3 v2 library lacks a unique common rule")
        sources = set(manifest.get("source_task_ids") or [])
        covered = {str(case) for s in skills for case in s["metadata"]["source_tasks"]}
        if not sources or covered != sources:
            raise ValueError("L3 v2 does not cover all frozen L1 successes")
        if set(by_name["l3v2_common"]["metadata"]["source_tasks"]) != sources:
            raise ValueError("L3 v2 common rule lacks full source coverage")
        self.skills = by_name
        self.sources = sources
        self.max_chars = max_chars

    def build_for_case(self, case_id: str, case_context: str) -> VEPBundle:
        if case_id in self.sources:
            raise ValueError("L3 v2 training/test holdout violation")
        if not case_context.strip():
            raise ValueError("L3 v2 needs the issue text before Act")
        scores: dict[str, int] = {}
        evidence: dict[str, tuple[str, ...]] = {}
        candidates: list[tuple[int, str]] = []
        for name, skill in self.skills.items():
            if name == "l3v2_common":
                continue
            total = 0
            matched = []
            for pattern, weight in skill["metadata"]["trigger_patterns"]:
                result = re.search(pattern, case_context, re.I)
                if result:
                    total += int(weight)
                    matched.append(result.group(0))
            scores[name] = total
            evidence[name] = tuple(matched)
            threshold = int(skill["metadata"]["selection_threshold"])
            if total >= threshold:
                candidates.append((total, name))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        names = ["l3v2_common"]
        if candidates:
            names.append(candidates[0][1])
        header = (
            f"## MIRCA L3 v2: frozen lessons from {len(self.sources)} successful training L1 recoveries\n"
            "Apply these checks only where relevant. The issue, code, and tests determine the fix.\n"
        )
        blocks = [header]
        source_ids = set()
        for name in names:
            skill = self.skills[name]
            blocks.append(f"\n### {name}\n{skill['content']}\n")
            source_ids.update(skill["metadata"]["source_tasks"])
        instructions = "".join(blocks).rstrip()
        if len(instructions) > self.max_chars:
            raise ValueError(f"L3 v2 pre-case prefix exceeds {self.max_chars} characters")
        return VEPBundle(case_id, instructions, tuple(names), tuple(sorted(source_ids)),
                          scores, evidence)
