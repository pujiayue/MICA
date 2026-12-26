"""Runtime contracts for historical and 2026-09-17 MIRCA L2/L3 algorithms.

Classes whose names start with ``L2`` below the ``OLD L2`` marker preserve the
completed historical experiment. New prospective runs must use
``SequentialMultiMIGate`` and ``TransactionalL2Scheduler``.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from mirca.evaluation.localized_redo import (
    FrozenLocalizationResult,
    RedoEvidence,
    assert_rollback_matches_locator,
    compose_redo_feedback,
    validate_locator_payload,
)


class CAVerdict(str, Enum):
    CONTINUE = "continue"
    WARN = "warn"
    STEP_ERROR = "step_error"


@dataclass(frozen=True)
class L2TriggerConfig:
    # ``None`` means not calibrated yet. Environment errors can still be
    # inspected in development, but a formal L2 run must call ``formal_ready``.
    entropy_norm_threshold: float | None = None
    top1_prob_threshold: float = 0.20
    enable_entropy: bool = True
    enable_env_error: bool = True
    # Formal L2 has exactly two gates: train-calibrated entropy or an explicit
    # environment error. Historical loop/repetition heuristics remain available
    # only when a non-formal caller opts in.
    enable_repeated_error: bool = False
    enable_stuck_loop: bool = False
    repeat_count: int = 2
    max_ca_calls: int = 5
    rollback_offset: int = 0

    def __post_init__(self) -> None:
        if self.entropy_norm_threshold is not None and not 0 <= self.entropy_norm_threshold <= 1:
            raise ValueError("entropy_norm_threshold must be within [0, 1]")
        if not 0 <= self.top1_prob_threshold <= 1:
            raise ValueError("top1_prob_threshold must be within [0, 1]")
        if self.repeat_count < 2:
            raise ValueError("repeat_count must be >= 2")
        if self.max_ca_calls < 0:
            raise ValueError("max_ca_calls must be >= 0")
        if self.rollback_offset not in (0, 1):
            raise ValueError("rollback_offset must be 0 or 1")

    def formal_ready(self) -> None:
        if self.enable_entropy and self.entropy_norm_threshold is None:
            raise ValueError(
                "formal L2 requires an entropy threshold calibrated and frozen on the train split"
            )

    @classmethod
    def from_frozen_manifest(cls, path: str | Path, **overrides) -> "L2TriggerConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("frozen") is not True:
            raise ValueError("L2 entropy calibration manifest is not frozen")
        if payload.get("split_role") != "train":
            raise ValueError("L2 entropy threshold must be calibrated on train only")
        if payload.get("metric") != "topk_normalized_entropy":
            raise ValueError("unsupported L2 entropy metric")
        if int(payload.get("test_observation_count") or 0) != 0:
            raise ValueError("L2 entropy calibration contains test observations")
        return cls(
            entropy_norm_threshold=float(payload["threshold"]),
            **overrides,
        )


@dataclass(frozen=True)
class StepRuntimeSignal:
    step_id: str
    step_index: int
    action_type: str
    action_content: str
    observation: str = ""
    exit_code: int | None = None
    logits_entropy: float | None = None
    entropy_k: int | None = None
    top1_prob: float | None = None
    probe_is_mock: bool = False
    entropy_delta: float | None = None
    top1_top2_margin: float | None = None
    goal_alignment: float | None = None
    goal_alignment_delta: float | None = None
    tool_observation_consistency: float | None = None
    environment_error: bool = False
    repeated_action: bool = False
    test_failure: bool = False
    execution_phase: str = "other"

    @property
    def entropy_norm(self) -> float | None:
        if self.logits_entropy is None or self.entropy_k is None or self.entropy_k <= 1:
            return None
        return max(0.0, min(1.0, self.logits_entropy / math.log(self.entropy_k)))


@dataclass(frozen=True)
class L2TriggerDecision:
    triggered: bool
    trigger_reasons: tuple[str, ...] = ()
    entropy_norm: float | None = None
    infra_error: bool = False
    error_signature: str = ""


@dataclass(frozen=True)
class CAMonitorResult:
    verdict: CAVerdict
    feedback: str = ""
    error_step_index: int | None = None
    error_type: str = "other"
    mechanism_explanation: str = ""
    retrieved_experiences: tuple[str, ...] = ()
    skill_ids: tuple[str, ...] = ()
    mi_doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class L2InterventionRecord:
    step_id: str
    step_index: int
    triggered: bool
    trigger_reasons: tuple[str, ...]
    logits_entropy: float | None
    entropy_k: int | None
    entropy_norm: float | None
    top1_prob: float | None
    ca_verdict: str | None
    rollback_step: int | None
    rerun_success: bool | None
    infra_error: bool = False
    error_type: str = "other"
    mechanism_explanation: str = ""
    retrieved_experiences: tuple[str, ...] = ()
    skill_ids: tuple[str, ...] = ()
    mi_doc_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


_INFRA = (
    re.compile(r"(docker|container).*(daemon|socket|cgroup|permission denied)", re.I),
    re.compile(r"(image|manifest).*(not found|missing|pull access denied)", re.I),
)
_ERROR = (
    re.compile(r"\bFAILED\b|FAIL_TO_PASS|AssertionError|assertion traceback", re.I),
    re.compile(r"\bTraceback \(most recent call last\)|\b[A-Za-z]+Error:", re.I),
    re.compile(r"\b[A-Za-z]+Exception:", re.I),
    re.compile(r"can't open file|no such file or directory|command not found", re.I),
    re.compile(r"patch does not apply|reversed .* patch|missing file", re.I),
)


def _error_signature(text: str) -> str:
    candidates = [
        line.strip()
        for line in text.splitlines()
        if any(pattern.search(line) for pattern in _ERROR)
    ]
    if not candidates:
        return ""
    value = re.sub(r"0x[0-9a-f]+|\b\d+\b", "<n>", candidates[-1].lower())
    return re.sub(r"\s+", " ", value)[:240]


class L2RuntimeScheduler:
    """old_L2: single signal gate -> CA -> current-step workspace rewind."""

    def __init__(self, config: L2TriggerConfig | None = None):
        self.config = config or L2TriggerConfig()
        self.reset_for_case()

    def reset_for_case(self) -> None:
        self._last_error = ""
        self._error_repeats = 0
        self._last_failed_action = ""
        self._action_repeats = 0
        self._ca_calls = 0

    def evaluate(self, signal: StepRuntimeSignal) -> L2TriggerDecision:
        text = signal.observation or ""
        if any(pattern.search(text) for pattern in _INFRA):
            return L2TriggerDecision(False, infra_error=True)
        reasons: list[str] = []
        entropy_norm = signal.entropy_norm
        high_entropy = (
            entropy_norm is not None
            and self.config.entropy_norm_threshold is not None
            and entropy_norm >= self.config.entropy_norm_threshold
        )
        if self.config.enable_entropy and not signal.probe_is_mock and high_entropy:
            reasons.append("entropy")
        signature = _error_signature(text)
        env_error = bool(signature) or (
            signal.exit_code is not None and signal.exit_code != 0 and bool(text.strip())
        )
        if self.config.enable_env_error and env_error:
            reasons.append("env_error")
        if signature and signature == self._last_error:
            self._error_repeats += 1
        elif signature:
            self._last_error, self._error_repeats = signature, 1
        else:
            self._last_error, self._error_repeats = "", 0
        if self.config.enable_repeated_error and self._error_repeats >= self.config.repeat_count:
            reasons.append("repeated_error")
        action = f"{signal.action_type}:{signal.action_content.strip()[:300]}"
        if env_error and action == self._last_failed_action:
            self._action_repeats += 1
        elif env_error:
            self._last_failed_action, self._action_repeats = action, 1
        else:
            self._last_failed_action, self._action_repeats = "", 0
        if self.config.enable_stuck_loop and self._action_repeats >= self.config.repeat_count:
            reasons.append("stuck_loop")
        reasons = list(dict.fromkeys(reasons))
        return L2TriggerDecision(
            bool(reasons) and self._ca_calls < self.config.max_ca_calls,
            tuple(reasons), entropy_norm, False, signature,
        )

    def process_step(
        self,
        signal: StepRuntimeSignal,
        ca_monitor: Callable[[StepRuntimeSignal, L2TriggerDecision], CAMonitorResult],
        rewind_step: Callable[[int, str], bool],
    ) -> L2InterventionRecord:
        decision = self.evaluate(signal)
        verdict = rollback = success = None
        monitor_result = CAMonitorResult(CAVerdict.CONTINUE)
        if decision.triggered:
            self._ca_calls += 1
            monitor_result = ca_monitor(signal, decision)
            verdict = monitor_result.verdict.value
            if monitor_result.verdict is CAVerdict.STEP_ERROR:
                selected_step = monitor_result.error_step_index or signal.step_index
                rollback = max(1, selected_step - self.config.rollback_offset)
                success = bool(rewind_step(rollback, monitor_result.feedback))
        return L2InterventionRecord(
            signal.step_id, signal.step_index, decision.triggered,
            decision.trigger_reasons, signal.logits_entropy, signal.entropy_k,
            decision.entropy_norm, signal.top1_prob, verdict, rollback, success,
            decision.infra_error, monitor_result.error_type,
            monitor_result.mechanism_explanation,
            monitor_result.retrieved_experiences,
            monitor_result.skill_ids,
            monitor_result.mi_doc_ids,
        )


@dataclass(frozen=True)
class L3InstructionBundle:
    case_id: str
    instructions: str
    experience_names: tuple[str, ...]
    source_task_ids: tuple[str, ...]
    source_benchmark: str


class L3ExperienceInjector:
    """old_L3: select a pre-case block from the historical L1 experience."""

    def __init__(self, library_path: str | Path, *, max_chars: int = 4000,
                 experience_names: Sequence[str] | None = None,
                 strict_holdout: bool = True,
                 manifest_path: str | Path | None = None,
                 require_formal_manifest: bool = False,
                 max_experiences: int = 3):
        library_path = Path(library_path)
        library_payload = json.loads(library_path.read_text(encoding="utf-8"))
        skills = list(library_payload.get("skills", []))
        self._manifest: dict = {}
        if manifest_path is not None:
            self._manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if require_formal_manifest:
            self._validate_manifest(library_path, skills)
        if experience_names is not None:
            wanted = set(experience_names)
            skills = [item for item in skills if item.get("name") in wanted]
            missing = wanted - {item.get("name") for item in skills}
            if missing:
                raise ValueError(f"unknown L3 experience names: {sorted(missing)}")
        self._skills = sorted(skills, key=lambda item: item.get("name", ""))
        self._max_chars = max_chars
        self._strict_holdout = strict_holdout
        self._require_case_context = require_formal_manifest
        if max_experiences < 1:
            raise ValueError("max_experiences must be >= 1")
        self._max_experiences = max_experiences

    def _validate_manifest(self, library_path: Path, skills: list[dict]) -> None:
        manifest = self._manifest
        if manifest.get("source_method") not in {"formal_l1", "old_L1"}:
            raise ValueError("old_L3 experience must come from successful old_L1")
        if manifest.get("frozen") is not True:
            raise ValueError("formal L2/L3 experience manifest is not frozen")
        if int(manifest.get("official_resolved_source_count") or 0) < 1:
            raise ValueError("formal L2/L3 experience has no officially resolved L1 source")
        if int(manifest.get("test_trajectory_count") or 0) != 0:
            raise ValueError("formal L2/L3 experience manifest contains held-out test trajectories")
        if int(manifest.get("experience_count") or -1) != len(skills):
            raise ValueError("experience count does not match frozen manifest")
        digest = hashlib.sha256(library_path.read_bytes()).hexdigest()
        if manifest.get("library_sha256") != digest:
            raise ValueError("experience library hash does not match frozen manifest")

    @staticmethod
    def _runtime_content(skill: Mapping[str, object]) -> str:
        content = str(skill.get("content", ""))
        return content.split("## MI signal indicators", 1)[0].split("## MI insight", 1)[0].strip()

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            token for token in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower())
            if token not in {"the", "and", "for", "with", "from", "this", "that"}
        }

    def _select_for_case(self, case_id: str, case_context: str) -> list[dict]:
        if self._require_case_context and not case_context.strip():
            raise ValueError("formal L3 requires case context for selective experience retrieval")
        query = self._tokens(case_context)
        repo = case_id.split("__", 1)[0].lower()
        ranked: list[tuple[float, str, dict]] = []
        for item in self._skills:
            metadata = item.get("metadata", {})
            metadata = metadata if isinstance(metadata, Mapping) else {}
            sources = {str(value) for value in metadata.get("source_tasks", [])}
            if self._strict_holdout and case_id in sources:
                raise ValueError(f"L3 leakage guard: target case {case_id!r} occurs in L1 source tasks")
            text = " ".join((
                str(item.get("name", "")), str(item.get("document", "")),
                self._runtime_content(item), str(metadata.get("error_type_origin", "")),
            ))
            skill_tokens = self._tokens(text)
            overlap = len(query & skill_tokens) / max(1, len(query | skill_tokens)) if query else 0.0
            source_repos = {task.split("__", 1)[0].lower() for task in sources}
            repo_bonus = 0.15 if repo and repo in source_repos else 0.0
            # Non-formal callers without context retain deterministic compatibility;
            # formal callers must supply context and may legitimately select nothing.
            score = overlap + repo_bonus + (1.0 if not query and not self._require_case_context else 0.0)
            if score > 0:
                ranked.append((score, str(item.get("name", "")), item))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        return [row[2] for row in ranked[: self._max_experiences]]

    def build_for_case(self, case_id: str, case_context: str = "") -> L3InstructionBundle:
        all_sources = {
            str(value)
            for item in self._skills
            for value in (
                item.get("metadata", {}).get("source_tasks", [])
                if isinstance(item.get("metadata", {}), Mapping) else []
            )
        }
        if self._strict_holdout and case_id in all_sources:
            raise ValueError(f"L3 leakage guard: target case {case_id!r} occurs in L1 source tasks")
        selected = self._select_for_case(case_id, case_context)
        header = (
            "## MIRCA L3 — L1 CA-Rewind Generalized Experience\n"
            "The following frozen experiences were selected once for this case from "
            "officially successful L1 recoveries. Do not evolve them at runtime.\n"
        )
        blocks, names, size, sources, benchmarks = [header], [], len(header), set(), set()
        for item in selected:
            name = str(item.get("name", "unnamed"))
            block = f"\n### {name}\n{self._runtime_content(item)}\n"
            if size + len(block) <= self._max_chars:
                blocks.append(block)
                names.append(name)
                size += len(block)
                metadata = item.get("metadata", {})
                if isinstance(metadata, Mapping):
                    sources.update(str(value) for value in metadata.get("source_tasks", []))
                    if metadata.get("source_benchmark"):
                        benchmarks.add(str(metadata["source_benchmark"]))
        if selected and not names:
            raise ValueError("L3 max_chars is too small for any selected experience")
        if not selected:
            blocks.append("\nNo frozen L1 experience matched this case; use the base policy.\n")
        return L3InstructionBundle(case_id, "".join(blocks).rstrip(), tuple(names),
                                   tuple(sorted(sources)), ",".join(sorted(benchmarks)))


def prepend_l3_instructions(base_instructions: str, bundle: L3InstructionBundle) -> str:
    """The sole runtime L3 mutation: prepend once before case execution."""
    return f"{bundle.instructions}\n\n{base_instructions}".strip()


class L2CriticalMonitor:
    """old_L2 CA+MI monitor retained for historical reproduction only."""

    def __init__(self, critical_agent, experience_injector: L3ExperienceInjector,
                 *, min_confidence: float = 0.25):
        self._ca = critical_agent
        self._experience_injector = experience_injector
        self._min_confidence = min_confidence

    def analyze(self, signal: StepRuntimeSignal, decision: L2TriggerDecision,
                trajectory_path: str | Path) -> CAMonitorResult:
        from mirca.act_agent.trajectory_recorder import TrajectoryRecorder

        meta, _ = TrajectoryRecorder.load(trajectory_path)
        bundle = self._experience_injector.build_for_case(
            meta.task_id, meta.task_description
        )
        trigger_text = ", ".join(decision.trigger_reasons)
        result = self._ca.analyze_at_step(
            trajectory_path=str(trajectory_path),
            error_step_id=signal.step_id,
            locator_reason=(
                f"Online external monitor trigger={trigger_text}. "
                f"Current observation: {signal.observation[:500]}"
            ),
            error_type="other",
            external_knowledge=bundle.instructions,
        )
        if result.no_error_detected or result.confidence < self._min_confidence:
            return CAMonitorResult(
                CAVerdict.WARN,
                mechanism_explanation=result.mechanism_explanation,
                retrieved_experiences=bundle.experience_names,
                skill_ids=tuple(result.retrieved_skill_ids),
                mi_doc_ids=tuple(result.mi_doc_ids),
            )
        feedback = self._ca.generate_act_feedback(str(trajectory_path), result)
        return CAMonitorResult(
            CAVerdict.STEP_ERROR,
            feedback=feedback,
            error_step_index=signal.step_index,
            error_type=result.predicted_error_type or "other",
            mechanism_explanation=result.mechanism_explanation,
            retrieved_experiences=bundle.experience_names,
            skill_ids=tuple(result.retrieved_skill_ids),
            mi_doc_ids=tuple(result.mi_doc_ids),
        )


# ---------------------------------------------------------------------------
# NEW L2 (2026-09-17): gate -> independent locator -> frozen step -> redo
# ---------------------------------------------------------------------------


class GateAction(str, Enum):
    CONTINUE = "continue"
    WARN = "warn"
    INSPECT = "inspect"


@dataclass(frozen=True)
class MultiSignalGateConfig:
    """Frozen model/dataset/phase calibration for the new L2 risk gate."""

    model: str
    dataset: str
    execution_phase: str
    # Formal SWE runs span exploration, editing, and testing.  A phase-aware
    # manifest keeps one frozen threshold table per phase instead of forcing a
    # single calibration onto every runtime step.  Flat fields remain for
    # backward-compatible unit experiments with one explicitly fixed phase.
    phase_thresholds: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    entropy_threshold: float | None = None
    entropy_delta_threshold: float | None = None
    top1_probability_threshold: float | None = None
    top1_top2_margin_threshold: float | None = None
    goal_alignment_threshold: float | None = None
    goal_alignment_delta_threshold: float | None = None
    tool_observation_consistency_threshold: float | None = None
    sequence_window: int = 3
    sequence_required: int = 2
    independent_signal_required: int = 2
    cooldown_steps: int = 4
    max_strong_interventions: int = 2
    locator_window_steps: int = 8
    enable_multi_signal_gate: bool = True
    enable_sequence_trigger: bool = True
    enable_locator: bool = True
    enable_transactional_restore: bool = True
    enable_dynamic_mi_skills: bool = True
    frozen: bool = True
    calibration_split: str = "train_dev"
    heldout_test_observation_count: int = 0
    # v2 groups correlated measurements; old manifests retain their old behavior.
    repair_revision: str = "v1"
    inspection_cooldown_steps: int = 4
    min_steps_before_soft_inspect: int = 8
    redo_action_limit: int = 8

    def __post_init__(self) -> None:
        for name in (
            "entropy_threshold", "top1_probability_threshold",
            "top1_top2_margin_threshold", "goal_alignment_threshold",
            "tool_observation_consistency_threshold",
        ):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if self.sequence_window < 2 or self.sequence_required < 2:
            raise ValueError("sequence trigger requires at least 2 observations")
        if self.sequence_required > self.sequence_window:
            raise ValueError("sequence_required cannot exceed sequence_window")
        if self.independent_signal_required < 2:
            raise ValueError("independent_signal_required must be >= 2")
        if self.cooldown_steps < 0 or self.max_strong_interventions < 0:
            raise ValueError("cooldown/intervention limits must be non-negative")
        if self.locator_window_steps < 2:
            raise ValueError("locator_window_steps must be >= 2")
        if self.phase_thresholds:
            allowed = {"explore", "edit", "test"}
            unknown = set(self.phase_thresholds) - allowed
            if unknown:
                raise ValueError(f"unsupported calibrated execution phases: {sorted(unknown)}")
            bounded = {
                "entropy_threshold", "top1_probability_threshold",
                "top1_top2_margin_threshold", "goal_alignment_threshold",
                "tool_observation_consistency_threshold",
            }
            for phase, thresholds in self.phase_thresholds.items():
                for name, value in thresholds.items():
                    if name in bounded and not 0.0 <= float(value) <= 1.0:
                        raise ValueError(
                            f"{phase}.{name} must be within [0, 1]"
                        )

    def formal_ready(self) -> None:
        if not self.frozen:
            raise ValueError("new L2 gate calibration is not frozen")
        if self.calibration_split not in {"train", "dev", "train_dev"}:
            raise ValueError("new L2 thresholds must be calibrated on train/dev")
        if self.heldout_test_observation_count:
            raise ValueError("new L2 calibration contains held-out test observations")
        required_names = (
            "entropy_threshold", "entropy_delta_threshold",
            "top1_probability_threshold", "top1_top2_margin_threshold",
            "goal_alignment_threshold", "goal_alignment_delta_threshold",
            "tool_observation_consistency_threshold",
        )
        if self.phase_thresholds:
            if self.execution_phase != "phase_aware":
                raise ValueError("phase threshold tables require execution_phase=phase_aware")
            missing_phases = {"explore", "edit", "test"} - set(self.phase_thresholds)
            if missing_phases:
                raise ValueError(
                    f"new L2 phase calibration is incomplete: {sorted(missing_phases)}"
                )
            for phase, thresholds in self.phase_thresholds.items():
                missing = [name for name in required_names if thresholds.get(name) is None]
                if missing:
                    raise ValueError(
                        f"new L2 {phase} calibration omits thresholds: {missing}"
                    )
        else:
            required = tuple(getattr(self, name) for name in required_names)
            if any(value is None for value in required):
                raise ValueError(
                    "new L2 requires frozen uncertainty and confident-error thresholds"
                )

    @classmethod
    def from_frozen_manifest(
        cls, path: str | Path, *, model: str, dataset: str,
        execution_phase: str, **overrides: Any,
    ) -> "MultiSignalGateConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        calibration_key = payload.get("calibration_key") or {}
        expected = {
            "model": model,
            "dataset": dataset,
            "execution_phase": execution_phase,
        }
        if any(str(calibration_key.get(key)) != str(value) for key, value in expected.items()):
            raise ValueError(
                f"gate calibration key mismatch: expected={expected}, got={calibration_key}"
            )
        values = {
            key: payload.get(key)
            for key in cls.__dataclass_fields__
            if key in payload and key not in {"model", "dataset", "execution_phase"}
        }
        values.update(overrides)
        result = cls(
            model=model,
            dataset=dataset,
            execution_phase=execution_phase,
            **values,
        )
        result.formal_ready()
        return result


@dataclass(frozen=True)
class GateDecision:
    action: GateAction
    trigger_step: int
    signal_names: tuple[str, ...] = ()
    hard_trigger: bool = False
    shadow_warning: bool = False
    infra_error: bool = False
    risk_branch: str = "none"

    def __post_init__(self) -> None:
        # The gate decides only *when to inspect*. Rollback is intentionally not
        # a field in this schema and cannot leak through an ad-hoc attribute.
        if "rollback_step" in self.__dict__:
            raise AssertionError("risk gate cannot specify rollback_step")


class SequentialMultiMIGate:
    """Multi-signal gate with sequence triggering, hysteresis, and cooldown."""

    def __init__(self, config: MultiSignalGateConfig):
        self.config = config
        self.config.formal_ready()
        self.reset_for_case()

    def reset_for_case(self) -> None:
        self._recent: deque[bool] = deque(maxlen=self.config.sequence_window)
        self._cooldown_remaining = 0
        self._strong_interventions = 0
        self._observations = 0

    @property
    def strong_interventions(self) -> int:
        return self._strong_interventions

    @property
    def cooldown_remaining(self) -> int:
        return self._cooldown_remaining

    def _thresholds(self, signal: StepRuntimeSignal) -> Mapping[str, float | None]:
        if self.config.phase_thresholds:
            thresholds = self.config.phase_thresholds.get(signal.execution_phase)
            if thresholds is None:
                raise ValueError(
                    "runtime signal phase has no frozen calibration: "
                    f"signal={signal.execution_phase}"
                )
            return thresholds
        if signal.execution_phase != self.config.execution_phase:
            raise ValueError(
                "runtime signal phase does not match its frozen calibration: "
                f"signal={signal.execution_phase}, calibration={self.config.execution_phase}"
            )
        return {
            name: getattr(self.config, name)
            for name in (
                "entropy_threshold", "entropy_delta_threshold",
                "top1_probability_threshold", "top1_top2_margin_threshold",
                "goal_alignment_threshold", "goal_alignment_delta_threshold",
                "tool_observation_consistency_threshold",
            )
        }

    def _signals(self, signal: StepRuntimeSignal) -> tuple[list[str], list[str], bool]:
        cfg = self.config
        thresholds = self._thresholds(signal)
        uncertainty: list[str] = []
        confident_error: list[str] = []
        entropy = signal.entropy_norm
        if not signal.probe_is_mock and entropy is not None \
                and entropy >= float(thresholds["entropy_threshold"]):
            uncertainty.append("entropy")
        if signal.entropy_delta is not None \
                and signal.entropy_delta >= float(thresholds["entropy_delta_threshold"]):
            uncertainty.append("entropy_delta")
        if signal.top1_prob is not None \
                and signal.top1_prob <= float(thresholds["top1_probability_threshold"]):
            uncertainty.append("low_top1_probability")
        if signal.top1_top2_margin is not None \
                and signal.top1_top2_margin <= float(thresholds["top1_top2_margin_threshold"]):
            uncertainty.append("low_top1_top2_margin")
        if signal.repeated_action:
            uncertainty.append("repeated_action")

        if signal.goal_alignment is not None \
                and signal.goal_alignment <= float(thresholds["goal_alignment_threshold"]):
            confident_error.append("low_goal_alignment")
        if signal.goal_alignment_delta is not None \
                and signal.goal_alignment_delta <= float(
                    thresholds["goal_alignment_delta_threshold"]
                ):
            confident_error.append("goal_alignment_drop")
        if signal.tool_observation_consistency is not None \
                and signal.tool_observation_consistency <= float(
                    thresholds["tool_observation_consistency_threshold"]
                ):
            confident_error.append("tool_observation_inconsistency")
        hard = bool(signal.environment_error or signal.test_failure)
        if signal.environment_error:
            confident_error.append("environment_error")
        if signal.test_failure:
            confident_error.append("test_failure")
        return uncertainty, confident_error, hard

    def evaluate(self, signal: StepRuntimeSignal) -> GateDecision:
        # Resolve/validate the phase before infra errors can bypass calibration
        # checks.  This also guarantees every recorded decision has a frozen
        # model/dataset/phase threshold provenance.
        self._thresholds(signal)
        if any(pattern.search(signal.observation or "") for pattern in _INFRA):
            return GateDecision(GateAction.CONTINUE, signal.step_index, infra_error=True)
        if not self.config.enable_multi_signal_gate:
            return GateDecision(GateAction.CONTINUE, signal.step_index)

        uncertainty, confident_error, hard = self._signals(signal)
        names = tuple(dict.fromkeys((*uncertainty, *confident_error)))
        self._observations += 1
        families = {
            ("probability" if name in {
                "entropy", "entropy_delta", "low_top1_probability", "low_top1_top2_margin"
            } else "goal_attention" if name in {
                "low_goal_alignment", "goal_alignment_drop"
            } else "environment" if name in {
                "tool_observation_inconsistency", "environment_error", "test_failure"
            } else name)
            for name in names
        }
        independent = len(families if self.config.repair_revision == "v2" else names) >= self.config.independent_signal_required
        weak_anomaly = bool(names)
        self._recent.append(weak_anomaly)
        sequence = (
            self.config.enable_sequence_trigger
            and weak_anomaly
            and sum(self._recent) >= self.config.sequence_required
        )
        wants_inspect = hard or independent or sequence
        if self.config.repair_revision == "v2" and not hard:
            wants_inspect = wants_inspect and self._observations >= self.config.min_steps_before_soft_inspect
        branch = (
            "hard" if hard else "confident_error" if confident_error
            else "uncertainty" if uncertainty else "none"
        )

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            if wants_inspect or weak_anomaly:
                return GateDecision(
                    GateAction.WARN, signal.step_index, names, hard,
                    shadow_warning=True, risk_branch=branch,
                )
            return GateDecision(GateAction.CONTINUE, signal.step_index)
        if self._strong_interventions >= self.config.max_strong_interventions:
            return GateDecision(
                GateAction.WARN if weak_anomaly else GateAction.CONTINUE,
                signal.step_index, names, hard,
                shadow_warning=weak_anomaly, risk_branch=branch,
            )
        if wants_inspect:
            if self.config.repair_revision == "v2":
                self._cooldown_remaining = self.config.inspection_cooldown_steps
                self._recent.clear()
            return GateDecision(GateAction.INSPECT, signal.step_index, names, hard,
                                risk_branch=branch)
        if weak_anomaly:
            return GateDecision(GateAction.WARN, signal.step_index, names,
                                risk_branch=branch)
        return GateDecision(GateAction.CONTINUE, signal.step_index)

    def record_strong_intervention(self) -> None:
        if self._strong_interventions >= self.config.max_strong_interventions:
            raise AssertionError("strong intervention cap exceeded")
        self._strong_interventions += 1
        self._cooldown_remaining = self.config.cooldown_steps
        self._recent.clear()


@dataclass(frozen=True)
class LocatorWindowStep:
    step_id: str
    step_index: int
    action_type: str
    action_content: str
    observation: str


@dataclass(frozen=True)
class WindowLocalizationRequest:
    task_id: str
    task_description: str
    trigger_step: int
    failure_signals: tuple[str, ...]
    window: tuple[LocatorWindowStep, ...]

    def to_locator_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_locator_payload(payload)
        return payload


class TransactionalCheckpoint(Protocol):
    error_step: int

    def restore(self) -> Mapping[str, bool]: ...


@dataclass(frozen=True)
class CorrectedExecutionResult:
    correction_dispatch_success: bool = False
    corrected_action_generated: bool = False
    corrected_action_executed: bool = False
    target_path_changed: bool = False
    patch_nonempty: bool = False
    targeted_test_success: bool = False
    post_intervention_validation_success: bool = False
    validation_evidence: str = ""
    validation_infrastructure_error: bool = False
    corrected_action_count: int = 0
    # Current-step adaptive L2 records action replacement separately from
    # issue-level test success. It must never be reported as a resolved case.
    current_step_reexecution_success: bool = False


@dataclass(frozen=True)
class NewL2InterventionRecord:
    gate_action: str
    trigger_step: int
    trigger_signals: tuple[str, ...]
    risk_branch: str
    shadow_warning: bool
    locator_backend: str | None = None
    locator_step: int | None = None
    locator_error_type: str = ""
    locator_error_reason: str = ""
    locator_feedback: str = ""
    locator_raw_output: str = ""
    locator_immutable_digest: str = ""
    locator_confidence: float | None = None
    locator_abstained: bool = False
    rollback_step: int | None = None
    checkpoint_restore_success: bool = False
    workspace_restore_success: bool = False
    conversation_restore_success: bool = False
    action_observation_restore_success: bool = False
    tool_state_restore_success: bool = False
    cursor_restore_success: bool = False
    budget_restore_success: bool = False
    correction_dispatch_success: bool = False
    corrected_action_generated: bool = False
    corrected_action_executed: bool = False
    target_path_changed: bool = False
    patch_nonempty: bool = False
    targeted_test_success: bool = False
    post_intervention_validation_success: bool = False
    mi_doc_ids: tuple[str, ...] = ()
    mi_raw_values: Mapping[str, Any] = field(default_factory=dict)
    mi_interpretation: str = ""
    skill_ids: tuple[str, ...] = ()
    skill_similarity: tuple[float, ...] = ()
    skill_applicability: tuple[str, ...] = ()
    no_skill_match: bool = False
    redo_feedback: str = ""
    fail_closed_reason: str = ""
    abort_case: bool = False
    rejected_redo_restored: bool = False
    validation_evidence: str = ""
    corrected_action_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["mi_raw_values"] = dict(self.mi_raw_values or {})
        return row


class TransactionalL2Scheduler:
    """New L2 orchestrator; callbacks keep locator/MI/redo roles disjoint."""

    def __init__(
        self,
        config: MultiSignalGateConfig,
        *,
        locator_backend: str,
        locator: Callable[[WindowLocalizationRequest], FrozenLocalizationResult],
        evidence_provider: Callable[[FrozenLocalizationResult, WindowLocalizationRequest], RedoEvidence],
        redo_executor: Callable[[TransactionalCheckpoint, str], CorrectedExecutionResult],
        localization_recorder: Callable[[FrozenLocalizationResult], None],
        continuation_checkpoint_factory: Callable[[], TransactionalCheckpoint] | None = None,
    ) -> None:
        if locator_backend not in {"agenttracer", "llm_judge"}:
            raise ValueError("new L2 locator must be agenttracer or llm_judge")
        self.config = config
        self.config.formal_ready()
        self.gate = SequentialMultiMIGate(config)
        self.locator_backend = locator_backend
        self.locator = locator
        self.evidence_provider = evidence_provider
        self.redo_executor = redo_executor
        if not callable(localization_recorder):
            raise ValueError("new L2 requires immutable localization storage")
        self.localization_recorder = localization_recorder
        self.continuation_checkpoint_factory = continuation_checkpoint_factory
        self.reset_for_case()

    def reset_for_case(self) -> None:
        self.gate.reset_for_case()
        self._history: list[LocatorWindowStep] = []
        self._checkpoints: dict[int, TransactionalCheckpoint] = {}

    def register_step(
        self, signal: StepRuntimeSignal, checkpoint: TransactionalCheckpoint,
    ) -> GateDecision:
        if checkpoint.error_step != signal.step_index:
            raise AssertionError("checkpoint must represent clean state before this step")
        self._history.append(LocatorWindowStep(
            signal.step_id, signal.step_index, signal.action_type,
            signal.action_content, signal.observation,
        ))
        self._checkpoints[signal.step_index] = checkpoint
        if self.config.repair_revision == "v2":
            # Full conversation snapshots are expensive; only the locator's
            # recoverable window can ever be selected, not the whole case.
            self._history = self._history[-self.config.locator_window_steps:]
            retained = {row.step_index for row in self._history}
            self._checkpoints = {index: value for index, value in self._checkpoints.items()
                                 if index in retained}
        return self.gate.evaluate(signal)

    def commit_corrected_step(
        self, *, rollback_step: int, corrected_signal: StepRuntimeSignal,
    ) -> None:
        """Replace the failed suffix with the actually executed corrected step.

        The corrected action is generated while ``process_step`` is inside its
        transaction, so it must not recursively open another inspection.  Once
        the transaction returns, the transport calls this method to make the
        corrected action the new accepted history head.  Cooldown still applies
        to all later ordinary actions.
        """
        if corrected_signal.step_index != rollback_step:
            raise AssertionError("corrected action must execute at rollback_step")
        checkpoint = self._checkpoints.get(rollback_step)
        if checkpoint is None or checkpoint.error_step != rollback_step:
            raise AssertionError("corrected action must reuse the clean pre-step checkpoint")
        self._history = [
            row for row in self._history if row.step_index < rollback_step
        ]
        self._checkpoints = {
            step: value for step, value in self._checkpoints.items()
            if step < rollback_step
        }
        self._history.append(LocatorWindowStep(
            corrected_signal.step_id, corrected_signal.step_index,
            corrected_signal.action_type, corrected_signal.action_content,
            corrected_signal.observation,
        ))
        self._checkpoints[rollback_step] = checkpoint

    def process_step(
        self, *, task_id: str, task_description: str,
        signal: StepRuntimeSignal, checkpoint: TransactionalCheckpoint,
    ) -> NewL2InterventionRecord:
        decision = self.register_step(signal, checkpoint)
        base = dict(
            gate_action=decision.action.value,
            trigger_step=decision.trigger_step,
            trigger_signals=decision.signal_names,
            risk_branch=decision.risk_branch,
            shadow_warning=decision.shadow_warning,
        )
        if decision.action is not GateAction.INSPECT:
            return NewL2InterventionRecord(**base)
        if not self.config.enable_locator:
            return NewL2InterventionRecord(
                **base, fail_closed_reason="locator_disabled_ablation",
            )

        window = tuple(row for row in self._history[-self.config.locator_window_steps:]
                       if row.step_index in self._checkpoints)
        request = WindowLocalizationRequest(
            task_id, task_description, signal.step_index,
            (() if self.config.repair_revision == "v2" else decision.signal_names), window,
        )
        request.to_locator_payload()  # assertion: no MI/skills in locator input
        localization = self.locator(request)
        if localization.locator_backend != self.locator_backend:
            raise AssertionError("locator backend differs from method contract")
        self.localization_recorder(localization)
        localized = dict(
            **base,
            locator_backend=localization.locator_backend,
            locator_step=localization.error_step,
            locator_error_type=localization.error_type,
            locator_error_reason=localization.error_reason,
            locator_feedback=localization.locator_feedback,
            locator_raw_output=localization.locator_raw_output,
            locator_immutable_digest=localization.immutable_digest,
            locator_confidence=localization.confidence,
            locator_abstained=localization.abstained,
        )
        if localization.abstained:
            assert_rollback_matches_locator(localization, None)
            return NewL2InterventionRecord(
                **{**localized, "gate_action": GateAction.WARN.value},
                fail_closed_reason="locator_abstain",
            )
        if localization.error_step not in {row.step_index for row in window}:
            raise AssertionError("locator selected a step outside the frozen window")

        if not self.config.enable_dynamic_mi_skills:
            return NewL2InterventionRecord(
                **{**localized, "gate_action": GateAction.WARN.value},
                fail_closed_reason="dynamic_mi_skills_disabled_ablation",
            )
        try:
            evidence = self.evidence_provider(localization, request)
        except RuntimeError as exc:
            if self.config.repair_revision != "v2" or not str(exc).startswith((
                "MI_INFRASTRUCTURE:", "SKILL_RETRIEVAL_INFRASTRUCTURE:",
            )):
                raise
            # No workspace/history has been changed yet. Missing evidence means
            # warn/no intervention, not aborting the whole otherwise valid task.
            return NewL2InterventionRecord(
                **{**localized, "gate_action": GateAction.WARN.value},
                fail_closed_reason=f"evidence_unavailable: {exc}",
            )
        localization.assert_same_location(
            error_step=localization.error_step,
            error_step_id=localization.error_step_id,
        )
        audit = evidence.to_audit_dict()
        evidence_fields = dict(
            mi_doc_ids=tuple(audit["mi_doc_ids"]),
            mi_raw_values=audit["mi_raw_values"],
            mi_interpretation=audit["mi_interpretation"],
            skill_ids=tuple(audit["skill_ids"]),
            skill_similarity=tuple(audit["skill_similarity"]),
            skill_applicability=tuple(audit["skill_applicability"]),
            no_skill_match=bool(audit["no_skill_match"]),
        )
        if not evidence.automatic_redo_ready:
            return NewL2InterventionRecord(
                **{**localized, "gate_action": GateAction.WARN.value},
                **evidence_fields,
                fail_closed_reason="incomplete_mi_or_skill_audit",
            )
        redo_feedback = compose_redo_feedback(
            localization, evidence,
            next_actions=(
                "Re-check the locator-selected action and observation, generate and "
                "execute a corrected action, modify the real target path, then run "
                "the issue-specific tests before continuing."
            ),
        )
        transaction = self._checkpoints[localization.error_step]
        rollback_step = localization.error_step
        assert_rollback_matches_locator(localization, rollback_step)
        if not self.config.enable_transactional_restore:
            return NewL2InterventionRecord(
                **localized, **evidence_fields, rollback_step=rollback_step,
                redo_feedback=redo_feedback,
                fail_closed_reason="transactional_restore_disabled_ablation",
            )

        continuation = None
        if self.config.repair_revision == "v2":
            if self.continuation_checkpoint_factory is None:
                return NewL2InterventionRecord(
                    **{**localized, "gate_action": GateAction.WARN.value},
                    fail_closed_reason="missing_continuation_checkpoint_factory",
                )
            try:
                continuation = self.continuation_checkpoint_factory()
            except Exception as exc:
                return NewL2InterventionRecord(
                    **{**localized, "gate_action": GateAction.WARN.value},
                    fail_closed_reason=f"continuation_checkpoint_unavailable: {exc}",
                )
        restore = dict(transaction.restore())
        required_restore = (
            "workspace", "conversation", "action_observation", "tool_state",
            "cursor", "budget",
        )
        restore_complete = all(restore.get(name) is True for name in required_restore)
        restore_fields = {
            "checkpoint_restore_success": restore_complete,
            "workspace_restore_success": restore.get("workspace") is True,
            "conversation_restore_success": restore.get("conversation") is True,
            "action_observation_restore_success": restore.get("action_observation") is True,
            "tool_state_restore_success": restore.get("tool_state") is True,
            "cursor_restore_success": restore.get("cursor") is True,
            "budget_restore_success": restore.get("budget") is True,
        }
        if not restore_complete:
            reverted = False
            if continuation is not None and restore.get("workspace"):
                reverted = all(v is True for v in continuation.restore().values())
            return NewL2InterventionRecord(
                **localized, **evidence_fields, **restore_fields,
                rollback_step=rollback_step, redo_feedback=redo_feedback,
                fail_closed_reason="transaction_restore_incomplete",
                rejected_redo_restored=reverted,
                abort_case=(bool(restore.get("workspace") and not reverted)
                            if self.config.repair_revision == "v2" else True),
            )

        try:
            outcome = self.redo_executor(transaction, redo_feedback)
        except Exception as exc:
            if continuation is None:
                raise
            outcome = CorrectedExecutionResult(validation_evidence=f"redo exception: {exc}")
        if outcome.post_intervention_validation_success and not (
            outcome.correction_dispatch_success
            and outcome.corrected_action_generated
            and outcome.corrected_action_executed
            and outcome.target_path_changed
            and outcome.patch_nonempty
            and outcome.targeted_test_success
        ):
            raise AssertionError("validation success requires every preceding redo stage")
        self.gate.record_strong_intervention()
        rejected_restored = False
        abort = False
        if continuation is not None and not outcome.post_intervention_validation_success:
            restored_continuation = dict(continuation.restore())
            rejected_restored = all(restored_continuation.get(name) is True for name in required_restore)
            abort = not rejected_restored
        return NewL2InterventionRecord(
            **localized, **evidence_fields, **restore_fields,
            rollback_step=rollback_step, redo_feedback=redo_feedback,
            correction_dispatch_success=outcome.correction_dispatch_success,
            corrected_action_generated=outcome.corrected_action_generated,
            corrected_action_executed=outcome.corrected_action_executed,
            target_path_changed=outcome.target_path_changed,
            patch_nonempty=outcome.patch_nonempty,
            targeted_test_success=outcome.targeted_test_success,
            post_intervention_validation_success=(
                outcome.post_intervention_validation_success
            ),
            rejected_redo_restored=rejected_restored,
            abort_case=abort,
            fail_closed_reason=("rejected_redo_restore_failed" if abort else
                                "redo_not_validated_reverted" if rejected_restored else ""),
            validation_evidence=outcome.validation_evidence,
            corrected_action_count=outcome.corrected_action_count,
        )


def validate_new_l1_knowledge_manifest(
    library_path: str | Path, manifest_path: str | Path,
) -> dict[str, Any]:
    """Validate frozen train-only redo knowledge for the new online methods.

    The preferred artifact is ``K_L1_new``.  A prior train-only skill/MI
    snapshot may be reused only through an explicit, auditable
    ``K_train_reused_user_authorized`` manifest.  This never relabels old L1
    results as new L1 results and cannot admit held-out trajectories.
    """
    library_path, manifest_path = Path(library_path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    knowledge_id = manifest.get("knowledge_id")
    reused = knowledge_id == "K_train_reused_user_authorized"
    if knowledge_id not in {"K_L1_new", "K_train_reused_user_authorized"}:
        raise ValueError(
            "new L2 requires K_L1_new or an explicit authorized train-only reuse manifest"
        )
    source_method = manifest.get("source_method")
    if reused:
        if manifest.get("reuse_authorized") is not True:
            raise ValueError("reused train knowledge requires reuse_authorized=true")
        if source_method not in {"formal_skills_training", "old_L1"}:
            raise ValueError("authorized reuse must identify its historical train source")
        if not str(manifest.get("reuse_reason") or "").strip():
            raise ValueError("authorized reuse must record a reason")
    elif source_method not in {
        "L1-AgentTracer", "L1-LLMJudge", "L1-new-combined"
    }:
        raise ValueError("K_L1_new must be regenerated from a new L1 variant")
    if manifest.get("frozen") is not True:
        raise ValueError("new L2 knowledge is not frozen")
    if int(manifest.get("official_resolved_source_count") or 0) < 1:
        raise ValueError("new L2 knowledge has no externally validated recovery")
    if int(manifest.get("experience_count") or 0) < 1:
        raise ValueError("new L2 knowledge contains no frozen experience")
    if manifest.get("split_role") not in {"train", "train_dev"}:
        raise ValueError("new L2 knowledge must be generated from train/dev only")
    if int(manifest.get("test_trajectory_count") or 0):
        raise ValueError("new L2 knowledge contains held-out test trajectories")
    digest = hashlib.sha256(library_path.read_bytes()).hexdigest()
    if manifest.get("library_sha256") != digest:
        raise ValueError("new L2 knowledge library hash differs from frozen manifest")
    return manifest
