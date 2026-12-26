"""Adaptive-taxonomy runtime monitoring for the AdaMAST comparison arm.

This module implements the runtime consumer described by AdaMAST: a taxonomy
is induced once from *training* failure traces, placed in the acting agent's
context, and reused at declared checkpoints without a separate judge call.

The experiment intentionally calls this the ``AdaMAST-inspired simplified``
arm unless the artifact records the paper's multi-annotator IAA gate.  The
distinction is encoded in the artifact and enforced by the launcher.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


VALID_AXES = {"A", "B", "C"}


@dataclass(frozen=True)
class FailureCode:
    code: str
    name: str
    axis: str
    definition: str
    evidence: list[str]
    mitigation: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FailureCode":
        code = str(value.get("code", "")).strip()
        axis = str(value.get("axis") or code.partition(".")[0]).upper().strip()
        if axis not in VALID_AXES:
            raise ValueError(f"failure code {code!r} has invalid axis {axis!r}")
        if not re.fullmatch(r"[ABC]\.\d+", code):
            raise ValueError(f"invalid failure-code identifier: {code!r}")
        name = str(value.get("name", "")).strip()
        definition = str(value.get("definition", "")).strip()
        mitigation = str(value.get("mitigation", "")).strip()
        evidence = [str(item).strip() for item in value.get("evidence", []) if str(item).strip()]
        if not name or not definition or not mitigation or not evidence:
            raise ValueError(f"failure code {code!r} is incomplete")
        return cls(
            code=code,
            name=name,
            axis=axis,
            definition=definition,
            evidence=evidence,
            mitigation=mitigation,
        )


@dataclass(frozen=True)
class AdaptiveFailureTaxonomy:
    method: str
    status: str
    model: str
    source_task_ids: list[str]
    forbidden_test_ids_sha256: str
    codes: list[FailureCode]
    iaa_gate: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def full_adamast_protocol(self) -> bool:
        return bool(self.iaa_gate.get("passed")) and int(
            self.iaa_gate.get("annotators", 0)
        ) >= 4

    @property
    def sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "AdaptiveFailureTaxonomy":
        value = json.loads(Path(path).read_text())
        taxonomy = cls(
            method=str(value.get("method", "")),
            status=str(value.get("status", "")),
            model=str(value.get("model", "")),
            source_task_ids=[str(item) for item in value.get("source_task_ids", [])],
            forbidden_test_ids_sha256=str(
                value.get("forbidden_test_ids_sha256", "")
            ),
            codes=[FailureCode.from_dict(item) for item in value.get("codes", [])],
            iaa_gate=dict(value.get("iaa_gate", {})),
            provenance=dict(value.get("provenance", {})),
        )
        if taxonomy.method not in {
            "adamast_inspired_simplified_monitor",
            "adamast_full_protocol",
        }:
            raise ValueError(f"unsupported taxonomy method: {taxonomy.method!r}")
        if not taxonomy.codes:
            raise ValueError("taxonomy has no failure codes")
        if len({item.code for item in taxonomy.codes}) != len(taxonomy.codes):
            raise ValueError("taxonomy contains duplicate code identifiers")
        return taxonomy


def canonical_id_sha256(ids: Iterable[str]) -> str:
    payload = "\n".join(sorted(set(ids))) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class MonitorCheckpoint:
    name: str
    step_index: int
    trigger: str


class AdaptiveFailureRuntimeMonitor:
    """Zero-extra-LLM-call checkpoint scheduler consumed by DualAgentRunner.

    The monitor injects the frozen codebook into the Act Agent system prompt and
    attaches short self-review gates to ordinary tool observations.  It never
    calls an external judge.  A bounded-repair instruction (maximum three) is
    part of every checkpoint.
    """

    checkpoint_order = ("post_exploration", "post_first_edit", "pre_submission")

    def __init__(
        self,
        taxonomy: AdaptiveFailureTaxonomy,
        *,
        exploration_actions: int = 3,
        fallback_post_edit_actions: int = 4,
        max_repairs: int = 3,
        general_task: bool = False,
    ):
        self.taxonomy = taxonomy
        self.exploration_actions = max(1, exploration_actions)
        self.fallback_post_edit_actions = max(1, fallback_post_edit_actions)
        self.max_repairs = max(1, max_repairs)
        self.general_task = general_task
        self.reset_for_task()

    def reset_for_task(self) -> None:
        self._fired: set[str] = set()
        self._checkpoints: list[MonitorCheckpoint] = []
        self._first_edit_step: int | None = None

    @property
    def checkpoints(self) -> list[MonitorCheckpoint]:
        return list(self._checkpoints)

    @staticmethod
    def _clip(text: str, limit: int) -> str:
        compact = " ".join(text.split())
        return compact if len(compact) <= limit else compact[: limit - 1] + "…"

    def system_prompt(self) -> str:
        codebook = "\n".join(
            f"- {item.code} {item.name}: {self._clip(item.definition, 180)} "
            f"Evidence: {self._clip(item.evidence[0], 100)}. "
            f"Mitigation: {self._clip(item.mitigation, 140)}"
            for item in self.taxonomy.codes
        )
        return (
            "[Adaptive Failure Taxonomy Runtime Monitor]\n"
            "This is a persistent failure vocabulary induced only from frozen training "
            "failures. It is not a reference solution and contains no test-case answer.\n"
            "At each monitor checkpoint, inspect only your recent actions, current diff, "
            "tool output, and unresolved hypotheses. State internally which listed codes "
            "fire and repair concrete evidence before continuing. Do not invent a fired "
            f"code. Perform at most {self.max_repairs} bounded repair attempts per gate.\n"
            "Required gates: after initial repository exploration; after the first edit; "
            "and before final submission after syntax/build/tests.\n\n"
            "Frozen failure codes:\n"
            f"{codebook}\n\n"
            f"Taxonomy artifact SHA256: {self.taxonomy.sha256}"
        )

    def _is_edit(self, action_type: str, action_content: str) -> bool:
        text = f"{action_type} {action_content}".lower()
        file_editor_command = re.search(
            r"(?:[\"']?command[\"']?\s*[:=]\s*[\"']?)"
            r"(?:str_replace|insert|create|write)\b",
            text,
        )
        file_editor_enum = any(marker in text for marker in (
            "fileeditorcommand.str_replace",
            "fileeditorcommand.insert",
            "fileeditorcommand.create",
            "fileeditorcommand.write",
        ))
        software_edit = bool(file_editor_command or file_editor_enum) or any(
            marker in text for marker in (
            '"command": "str_replace"', '"command": "insert"',
            '"command": "create"', '"command": "write"',
            "edit_file", "apply_patch", "write_file",
            )
        )
        if software_edit or not self.general_task:
            return software_edit
        return any(
            marker in text
            for marker in (
                "terminal",
                "browser",
                "mcp",
                "tavily",
                "python",
                "bash",
            )
        )

    @staticmethod
    def _is_verification(action_type: str, action_content: str) -> bool:
        text = f"{action_type} {action_content}".lower()
        return any(marker in text for marker in (
            "pytest", "tox ", "unittest", "compileall", "ruff ", "mypy ",
            "npm test", "cargo test", "make test", "git diff", "git status",
        ))

    def note_for_action(
        self, *, action_type: str, action_content: str, step_index: int
    ) -> tuple[str, str] | None:
        checkpoint = ""
        trigger = ""
        is_edit = self._is_edit(action_type, action_content)
        if self.general_task and step_index <= self.exploration_actions:
            is_edit = False

        if (
            "post_exploration" not in self._fired
            and step_index >= self.exploration_actions
            and not is_edit
        ):
            checkpoint, trigger = "post_exploration", "action_count"
        elif is_edit and "post_first_edit" not in self._fired:
            self._first_edit_step = step_index
            checkpoint, trigger = "post_first_edit", "first_edit"
        elif (
            self._first_edit_step is not None
            and "pre_submission" not in self._fired
            and (
                self._is_verification(action_type, action_content)
                or step_index - self._first_edit_step >= self.fallback_post_edit_actions
            )
        ):
            checkpoint = "pre_submission"
            trigger = (
                "verification_action"
                if self._is_verification(action_type, action_content)
                else "bounded_fallback"
            )

        if not checkpoint:
            return None
        self._fired.add(checkpoint)
        self._checkpoints.append(MonitorCheckpoint(checkpoint, step_index, trigger))
        code_names = ", ".join(item.code for item in self.taxonomy.codes)
        note = (
            f"[ADAPTIVE_TAXONOMY_CHECKPOINT:{checkpoint}]\n"
            "Pause before the next action. Review recent actions, current diff/tool "
            f"evidence, and unresolved hypotheses against: {code_names}. If a code "
            f"fires, repair it now (at most {self.max_repairs} attempts); otherwise "
            "continue. Before submission, require a minimal targeted change plus "
            "syntax/build and relevant tests."
        )
        return checkpoint, note

    def report(self) -> dict[str, Any]:
        fired = [item.name for item in self._checkpoints]
        return {
            "taxonomy_sha256": self.taxonomy.sha256,
            "taxonomy_method": self.taxonomy.method,
            "taxonomy_status": self.taxonomy.status,
            "full_adamast_protocol": self.taxonomy.full_adamast_protocol,
            "checkpoints": [asdict(item) for item in self._checkpoints],
            "required_checkpoints": list(self.checkpoint_order),
            "all_required_fired": set(self.checkpoint_order).issubset(fired),
            "runtime_extra_llm_calls": 0,
            "general_task_checkpoint_mapping": self.general_task,
        }
