"""Immutable localization and post-localization MI/skill redo contracts.

This module is the architectural boundary required by the 2026-09-17 MIRCA
protocol. A locator owns *where*; MI and skills own only *how to redo*.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


LOCATOR_BACKENDS = frozenset({"agenttracer", "llm_judge", "adamast"})
ACT_FEEDBACK_TARGET_MIN_CHARS = 1000
ACT_FEEDBACK_MAX_CHARS = 6000
ACT_FEEDBACK_ADDENDUM_MAX_CHARS = 1900
ACT_FEEDBACK_REDO_MAX_CHARS = 420
_FORBIDDEN_LOCATOR_KEYS = frozenset({
    "mi", "mi_docs", "mi_doc_ids", "mi_raw_values", "mi_interpretation",
    "skills", "skill_ids", "skill_similarity", "skill_applicability",
    "candidate_score", "root_score", "selection_score",
})


def _stable_digest(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class FrozenLocalizationResult:
    locator_backend: str
    error_step: int | None
    error_step_id: str
    error_type: str
    error_reason: str
    locator_feedback: str
    locator_raw_output: str
    confidence: float | None = None
    abstained: bool = False
    trajectory_digest: str = ""
    window_start_step: int | None = None
    window_end_step: int | None = None

    def __post_init__(self) -> None:
        if self.locator_backend not in LOCATOR_BACKENDS:
            raise ValueError(f"unsupported locator backend: {self.locator_backend}")
        if self.abstained:
            if self.error_step is not None or self.error_step_id:
                raise ValueError("abstained localization cannot contain an error step")
        elif self.error_step is None or self.error_step < 1 or not self.error_step_id:
            raise ValueError("localization requires a positive error_step and error_step_id")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("locator confidence must be within [0, 1]")

    @property
    def immutable_digest(self) -> str:
        return _stable_digest(asdict(self))

    def assert_same_location(self, *, error_step: int | None, error_step_id: str) -> None:
        if error_step != self.error_step or error_step_id != self.error_step_id:
            raise AssertionError(
                "MI/skills/CriticalAgent attempted to modify the frozen locator result: "
                f"frozen=({self.error_step}, {self.error_step_id}) "
                f"new=({error_step}, {error_step_id})"
            )


def freeze_localization(
    *, locator_backend: str, attribution: Any, trajectory_payload: Any,
    locator_feedback: str = "", window_start_step: int | None = None,
    window_end_step: int | None = None,
) -> FrozenLocalizationResult:
    """Normalize one locator output into a frozen, hashable value object."""
    error_step = getattr(attribution, "error_step_index", None)
    error_step_id = str(getattr(attribution, "error_step_id", "") or "")
    reason = str(getattr(attribution, "reason", "") or "")
    error_type = str(getattr(attribution, "error_type", "other") or "other")
    raw = str(getattr(attribution, "raw_output", "") or "")
    confidence = getattr(attribution, "confidence", None)
    abstained = bool(getattr(attribution, "abstained", False)) or (
        error_step in (None, 0, -1) or not error_step_id
    )
    if abstained:
        error_step, error_step_id = None, ""
    return FrozenLocalizationResult(
        locator_backend=locator_backend,
        error_step=error_step,
        error_step_id=error_step_id,
        error_type=error_type,
        error_reason=reason,
        locator_feedback=locator_feedback or reason,
        locator_raw_output=raw,
        confidence=confidence,
        abstained=abstained,
        trajectory_digest=_stable_digest(trajectory_payload),
        window_start_step=window_start_step,
        window_end_step=window_end_step,
    )


def assert_reused_pure_localization(
    localization: FrozenLocalizationResult, source: Mapping[str, Any]
) -> None:
    """Fail closed if a resumed L1 artifact drifts from the pure method's first round.

    The pure method may re-localize on its *own* later recovery trajectories;
    those step IDs do not belong to L1's diverging recovery trajectory.
    """
    rounds = source.get("rounds") or []
    first = rounds[0] if rounds else {}
    expected_backend = {
        "agentracer_pair_v1": "agenttracer",
        "llm_as_judge": "llm_judge",
        "adamast_inspired_recovery": "adamast",
        "adamast_inspired": "adamast",
        "adamast": "adamast",
    }.get(str(source.get("feedback_method") or "").lower())
    expected = (
        expected_backend,
        int(source["error_step_index"]),
        str(first.get("error_step_id") or source.get("error_step_id") or ""),
        str(source.get("locate_reason") or ""),
        str(first.get("ca_feedback") or ""),
    )
    actual = (
        localization.locator_backend,
        localization.error_step,
        localization.error_step_id,
        localization.error_reason,
        localization.locator_feedback,
    )
    if not all(expected) or actual != expected:
        raise RuntimeError(
            "new L1 localization differs from the reused pure-method "
            "first-round step, reason, or feedback"
        )


def persist_frozen_localization(path: str | Path, result: FrozenLocalizationResult) -> None:
    """Create one immutable localization artifact or verify an exact retry.

    Existing content is never overwritten. A resumed run may write the same
    value, but a changed locator answer for the same artifact path fails closed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(result), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != asdict(result):
            raise RuntimeError(f"immutable localization changed on resume: {path}")
        return
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def load_frozen_localization(
    path: str | Path,
    *,
    locator_backend: str,
    trajectory_payload: Any,
) -> FrozenLocalizationResult:
    """Load a prior immutable locator decision without invoking the locator again."""
    path = Path(path)
    result = FrozenLocalizationResult(**json.loads(path.read_text(encoding="utf-8")))
    if result.locator_backend != locator_backend:
        raise RuntimeError(
            f"immutable localization backend mismatch: "
            f"expected={locator_backend} actual={result.locator_backend} path={path}"
        )
    current_trajectory_digest = _stable_digest(trajectory_payload)
    if result.trajectory_digest != current_trajectory_digest:
        raise RuntimeError(f"immutable localization trajectory changed on resume: {path}")
    return result


@dataclass(frozen=True)
class SkillMatch:
    skill_id: str
    similarity: float
    applicability: str
    guidance: str
    entity_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class RedoEvidence:
    mi_probe_ran: bool
    mi_doc_ids: tuple[str, ...]
    mi_raw_values: Mapping[str, Any]
    mi_interpretation: str
    skill_retrieval_ran: bool
    skills: tuple[SkillMatch, ...] = ()
    no_skill_match: bool = False
    entity_type_check_passed: bool = True
    skill_query: str = ""
    execution_phase: str = "unknown"
    mi_calibration: Mapping[str, Any] = field(default_factory=dict)
    skill_min_similarity: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mi_raw_values", MappingProxyType(dict(self.mi_raw_values)))
        object.__setattr__(self, "mi_calibration", MappingProxyType(dict(self.mi_calibration)))
        if self.skills and self.no_skill_match:
            raise ValueError("skills and no_skill_match are mutually exclusive")
        if self.skill_retrieval_ran and not self.skills and not self.no_skill_match:
            raise ValueError("empty retrieval must be recorded as no_skill_match")

    @staticmethod
    def _contains_nonreal_probe_marker(value: Any) -> bool:
        if isinstance(value, Mapping):
            if value.get("_mock") is True or value.get("_approx") is True:
                return True
            return any(
                RedoEvidence._contains_nonreal_probe_marker(child)
                for child in value.values()
            )
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return any(
                RedoEvidence._contains_nonreal_probe_marker(child)
                for child in value
            )
        return False

    @property
    def automatic_redo_ready(self) -> bool:
        return bool(
            self.mi_probe_ran
            and self.mi_doc_ids
            and self.mi_raw_values
            and not self._contains_nonreal_probe_marker(self.mi_raw_values)
            and self.skill_retrieval_ran
            and (self.skills or self.no_skill_match)
            and self.entity_type_check_passed
        )

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "mi_probe_ran": self.mi_probe_ran,
            "mi_doc_ids": list(self.mi_doc_ids),
            "mi_raw_values": dict(self.mi_raw_values),
            "mi_interpretation": self.mi_interpretation,
            "skill_retrieval_ran": self.skill_retrieval_ran,
            "skill_ids": [row.skill_id for row in self.skills],
            "skill_similarity": [row.similarity for row in self.skills],
            "skill_applicability": [row.applicability for row in self.skills],
            "skill_guidance": [row.guidance for row in self.skills],
            "skill_entity_types": [list(row.entity_types) for row in self.skills],
            "no_skill_match": self.no_skill_match,
            "entity_type_check_passed": self.entity_type_check_passed,
            "skill_query": self.skill_query,
            "execution_phase": self.execution_phase,
            "mi_calibration": dict(self.mi_calibration),
            "skill_min_similarity": self.skill_min_similarity,
            "act_feedback_policy": {
                "name": "preserve_pure_locator_plus_mi_skills_v3",
                "target_min_chars": ACT_FEEDBACK_TARGET_MIN_CHARS,
                "max_chars": ACT_FEEDBACK_MAX_CHARS,
                "addendum_max_chars": ACT_FEEDBACK_ADDENDUM_MAX_CHARS,
                "redo_max_chars": ACT_FEEDBACK_REDO_MAX_CHARS,
                "locator_feedback_verbatim": True,
                "tail_truncation_forbidden": True,
                "compaction_order": ["skills", "mi", "task", "locator"],
                "full_mi_and_skills_are_audit_only": True,
            },
        }


def load_frozen_mi_calibration(path: str | Path) -> dict[str, Any]:
    """Load train/dev-only MI thresholds and reject held-out calibration."""
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    gate = payload.get("gate") if isinstance(payload.get("gate"), Mapping) else payload
    if not isinstance(gate, Mapping) or not isinstance(gate.get("phase_thresholds"), Mapping):
        raise ValueError(f"MI calibration has no phase_thresholds: {source}")
    if str(gate.get("calibration_split") or "") not in {"train", "dev", "train_dev"}:
        raise ValueError("MI calibration must be frozen on train/dev")
    if int(gate.get("heldout_test_observation_count") or 0) != 0:
        raise ValueError("held-out test observations cannot calibrate redo feedback")
    if gate.get("frozen") is not True:
        raise ValueError("MI calibration must be immutable/frozen")
    result = dict(gate)
    result["source_path"] = str(source)
    result["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return result


def _compact_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _find_numeric(value: Any, key: str) -> float | None:
    if isinstance(value, Mapping):
        if key in value:
            try:
                return float(value[key])
            except (TypeError, ValueError):
                pass
        for child in value.values():
            found = _find_numeric(child, key)
            if found is not None:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            found = _find_numeric(child, key)
            if found is not None:
                return found
    return None


def _task_context_summary(skill_query: str) -> str:
    wanted = ("Task description:", "Repository/file/API entities:", "Error signature:")
    rows = [line.strip() for line in skill_query.splitlines() if line.strip().startswith(wanted)]
    return _compact_text(" | ".join(rows), 260) or "task context retained in the audit record"


def _calibrated_mi_summary(evidence: RedoEvidence) -> str:
    calibration = dict(evidence.mi_calibration)
    thresholds_by_phase = calibration.get("phase_thresholds")
    phase = evidence.execution_phase if evidence.execution_phase in {"explore", "edit", "test"} else "explore"
    if not isinstance(thresholds_by_phase, Mapping) or not isinstance(
        thresholds_by_phase.get(phase), Mapping
    ):
        return (
            "calibration_unavailable: raw probes and the full mechanism report are "
            "kept for audit only; no uncalibrated numeric claim is sent to Act Agent."
        )
    thresholds = thresholds_by_phase[phase]
    specs = (
        ("entropy_norm", "entropy_threshold", ">="),
        ("top1_prob", "top1_probability_threshold", "<="),
        ("top1_top2_margin", "top1_top2_margin_threshold", "<="),
        ("attention_to_goal", "goal_alignment_threshold", "<="),
    )
    findings: list[str] = []
    for metric, threshold_name, direction in specs:
        observed = _find_numeric(evidence.mi_raw_values, metric)
        threshold = thresholds.get(threshold_name)
        if observed is None or threshold is None:
            continue
        threshold = float(threshold)
        risky = observed >= threshold if direction == ">=" else observed <= threshold
        findings.append(
            f"{metric}={observed:.4f} ({'risk' if risky else 'within-calibration'}, "
            f"train/dev {direction}{threshold:.4f})"
        )
    split = str(calibration.get("calibration_split") or "train/dev")
    prefix = f"phase={phase}; frozen calibration={split}. "
    if not findings:
        return prefix + "available probes do not map to a calibrated feature; raw values remain audit-only."
    return prefix + "; ".join(findings) + ". Uncalibrated probe fields remain audit-only."


def _skill_summary(evidence: RedoEvidence) -> str:
    if evidence.no_skill_match:
        threshold = (
            f" at cosine similarity >= {evidence.skill_min_similarity:.2f}"
            if evidence.skill_min_similarity is not None else ""
        )
        return f"no_skill_match: no entity-compatible frozen train skill matched{threshold}."
    rows = []
    for skill in evidence.skills:
        rows.append(
            f"[{skill.skill_id}] sim={skill.similarity:.3f}: "
            f"{_compact_text(skill.guidance, 150)}"
        )
    return "\n".join(f"- {row}" for row in rows)


def validate_locator_payload(payload: Mapping[str, Any]) -> None:
    """Assert MI/skills and candidate scores never enter a locator prompt."""
    def visit(value: Any, path: str = "root") -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).strip().lower()
                if normalized in _FORBIDDEN_LOCATOR_KEYS or normalized.startswith("mi_") \
                        or normalized.startswith("skill_"):
                    raise AssertionError(f"forbidden locator input {path}.{key}")
                visit(child, f"{path}.{key}")
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
    visit(payload)


def compose_redo_feedback(
    localization: FrozenLocalizationResult,
    evidence: RedoEvidence,
    *,
    next_actions: str,
    mode: str = "full",
) -> str:
    """Keep the pure locator feedback intact; append only MI/skills redo help.

    The paired pure method's feedback is not a compression candidate. Only
    the added task/MI/skill guidance is compacted, and redo actions stay last.
    """
    if localization.abstained:
        raise ValueError("cannot compose redo feedback for locator abstention")
    if not evidence.automatic_redo_ready:
        raise RuntimeError("redo evidence incomplete; fail closed to warn without rollback")
    redo_text = _compact_text(next_actions, ACT_FEEDBACK_REDO_MAX_CHARS)
    if not redo_text:
        raise RuntimeError("redo guidance is empty; refusing an unguided replay")
    pure_feedback = localization.locator_feedback
    if not pure_feedback.strip():
        raise RuntimeError("reused pure locator feedback is empty")

    if mode=="monitor":
        return pure_feedback
    if mode not in {"full","llm-only","mi-only","skills-only"}:
        raise ValueError("invalid feedback mode")
    mi_summary = _calibrated_mi_summary(evidence) if mode in {"mi-only","full"} else ""
    skill_summary = _skill_summary(evidence) if mode in {"skills-only","full"} else ""
    task_summary = _task_context_summary(evidence.skill_query)

    def render(*, task_limit: int, mi_limit: int, skill_limit: int) -> str:
        return (
            "\n\n[MIRCA addendum — locator above is unchanged]\n"
            f"Task context: {_compact_text(task_summary, task_limit)}\n\n"
            "1. Frozen locator diagnosis\n"
            f"- backend: {localization.locator_backend}\n"
            f"- error step: {localization.error_step}\n"
            "- original step, reason and feedback are preserved verbatim above.\n\n"
            + ("" if not mi_summary else "2. Calibrated MI summary for this step\n"
            f"- MI docs: {_compact_text(', '.join(evidence.mi_doc_ids), 80)}\n"
            f"- {_compact_text(mi_summary, mi_limit)}\n"
            "- Full raw MI values remain audit-only.\n\n")
            + ("" if not skill_summary else "3. Frozen train skills\n"
            f"{_compact_text(skill_summary, skill_limit)}\n\n")
            + "4. Redo and verification [PRESERVE]\n"
            f"{redo_text}"
        )

    budgets = (
        dict(task_limit=140, mi_limit=250, skill_limit=220),
        dict(task_limit=100, mi_limit=160, skill_limit=130),
        dict(task_limit=80, mi_limit=100, skill_limit=80),
    )
    for limits in budgets:
        addendum = render(**limits)
        feedback = pure_feedback + addendum
        if len(addendum) <= ACT_FEEDBACK_ADDENDUM_MAX_CHARS \
                and len(feedback) <= ACT_FEEDBACK_MAX_CHARS:
            if not feedback.startswith(pure_feedback):
                raise AssertionError("pure locator feedback was changed")
            if not feedback.endswith(redo_text):
                raise AssertionError("redo guidance was not preserved at feedback tail")
            return feedback
    raise RuntimeError(
        "verbatim locator plus MI/skills addendum exceeds Act-facing budget; "
        "refusing to truncate the pure-method diagnosis"
    )


def compose_redo_feedback_v4(
    localization: FrozenLocalizationResult,
    evidence: RedoEvidence,
) -> str:
    """Pair frozen pure feedback with MI/skills without a second code proposal.

    V3 appended free-form CA-generated instructions. Those instructions could
    contradict the reused locator (and were truncated mid-sentence at 420
    characters). V4 leaves implementation details to the original locator and
    Act Agent; the added text only prescribes inspection and verification.
    """
    redo = (
        f"At frozen step {localization.error_step}, follow the original locator's "
        "corrective guidance above. Reinspect the issue, target source and "
        "relevant tests; make the smallest issue-specific change, execute the "
        "related tests, and inspect the final patch. A test script or feedback "
        "message alone is not a repair."
    )
    return compose_redo_feedback(localization, evidence, next_actions=redo)


def _validation_failure_signal(output: str, limit: int = 130) -> str:
    """Extract one complete, bounded validator observation as quoted data."""
    lines = [" ".join(line.split()) for line in output.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    priorities = (
        ("ValueError:", "AttributeError:", "AssertionError:", "TypeError:"),
        ("FAILED ", "ERROR ", "FAIL: ", "ERROR: "),
        ("NO_PATCH:", "failed", "error"),
    )
    chosen = ""
    for group in priorities:
        candidates = [line for line in lines if any(token in line for token in group)]
        if candidates:
            chosen = candidates[-1]
            break
    if not chosen:
        return ""
    if len(chosen) > limit:
        chosen = chosen[:limit].rsplit(" ", 1)[0].rstrip(" ,:;") + "…"
    return chosen


def compose_redo_feedback_v5(
    localization: FrozenLocalizationResult,
    evidence: RedoEvidence,
    *,
    previous_validation_output: str = "",
    previous_patch_nonempty: bool = False,
) -> str:
    """Keep the locator frozen while grounding retries in real validation.

    Unlike v4, later rounds receive the prior round's validator observation.
    The observation is quoted as data; it cannot select another error step or
    supply a new unverified code implementation.
    """
    prefix = (
        f"At frozen step {localization.error_step}, follow the original locator "
        "diagnosis above. "
    )
    signal = _validation_failure_signal(previous_validation_output)
    if previous_validation_output and not previous_patch_nonempty:
        status = "Prior replay made no source patch. "
    elif previous_validation_output:
        status = "Prior patch did not pass validation. "
    else:
        status = ""
    if signal:
        status += f"Validator reported: '{signal}'. "
    tail = (
        "Reinspect the issue, target source and related tests; revise the "
        "failed edit, run relevant tests, and inspect the final diff."
    )
    redo = prefix + status + tail
    if len(redo) > ACT_FEEDBACK_REDO_MAX_CHARS:
        # Shorten only the quoted test observation, never an instruction.
        allowance = ACT_FEEDBACK_REDO_MAX_CHARS - len(prefix + status + tail) + len(signal)
        shorter = _validation_failure_signal(previous_validation_output, max(40, allowance))
        status = (
            ("Prior patch did not pass validation. " if previous_patch_nonempty
             else "Prior replay made no source patch. ")
            + (f"Validator reported: '{shorter}'. " if shorter else "")
        ) if previous_validation_output else ""
        redo = prefix + status + tail
    if len(redo) > ACT_FEEDBACK_REDO_MAX_CHARS:
        raise RuntimeError("v5 grounded redo guidance exceeds the action budget")
    return compose_redo_feedback(localization, evidence, next_actions=redo)


def assert_rollback_matches_locator(
    localization: FrozenLocalizationResult, rollback_step: int | None
) -> None:
    if localization.abstained:
        if rollback_step is not None:
            raise AssertionError("locator abstained but rollback was requested")
        return
    if rollback_step != localization.error_step:
        raise AssertionError(
            f"rollback_step={rollback_step} != locator.error_step={localization.error_step}"
        )
