"""Adaptive, current-step-only online L2. No locator or historical replay.

The sparse/dense transition and both risk thresholds are frozen on train/dev.
An intervention restores only the clean state immediately before the sampled
action, injects MI/skill guidance, and executes exactly one replacement action.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from mirca.evaluation.localized_redo import RedoEvidence
from mirca.evaluation.three_layer_scheduler import (
    CorrectedExecutionResult, StepRuntimeSignal, TransactionalCheckpoint,
)


_DIRECTION = {
    "entropy_norm": "high", "entropy_delta": "high",
    "top1_prob": "low", "top1_top2_margin": "low",
    "goal_alignment": "low", "goal_alignment_delta": "low",
}


@dataclass(frozen=True)
class AdaptiveCurrentStepConfig:
    model: str
    dataset: str
    execution_phase: str
    phase_thresholds: Mapping[str, Mapping[str, Mapping[str, float]]]
    initial_monitor_interval: int = 5
    max_strong_interventions: int = 10
    redo_action_limit: int = 1
    repair_revision: str = "v3_current_step"
    frozen: bool = True
    calibration_split: str = "train_dev"
    heldout_test_observation_count: int = 0

    def formal_ready(self) -> None:
        if self.repair_revision != "v3_current_step":
            raise ValueError("current-step L2 requires its own frozen revision")
        if not self.frozen or self.calibration_split not in {"train", "dev", "train_dev"}:
            raise ValueError("current-step L2 needs frozen train/dev calibration")
        if self.heldout_test_observation_count:
            raise ValueError("held-out test observations cannot calibrate L2")
        if self.execution_phase != "phase_aware":
            raise ValueError("current-step L2 needs phase-aware thresholds")
        if self.initial_monitor_interval < 2 or self.max_strong_interventions < 1:
            raise ValueError("invalid monitoring interval or intervention cap")
        if self.redo_action_limit != 1:
            raise ValueError("current-step redo must execute exactly one action")
        if set(self.phase_thresholds) != {"explore", "edit", "test"}:
            raise ValueError("explore/edit/test threshold tables are required")
        for phase, levels in self.phase_thresholds.items():
            if set(levels) != {"threshold1", "threshold2"}:
                raise ValueError(f"{phase} needs threshold1 and threshold2")
            first, second = levels["threshold1"], levels["threshold2"]
            if "entropy_norm" not in first or "entropy_norm" not in second:
                raise ValueError(f"{phase} needs two entropy thresholds")
            if set(first) != set(second) or set(first) - set(_DIRECTION):
                raise ValueError(f"{phase} threshold metrics do not match")
            for name in first:
                a, b = float(first[name]), float(second[name])
                if name in {"entropy_norm", "top1_prob", "top1_top2_margin", "goal_alignment"}:
                    if not (0 <= a <= 1 and 0 <= b <= 1):
                        raise ValueError(f"{phase}.{name} must be within [0,1]")
                if (_DIRECTION[name] == "high" and b <= a) or (
                    _DIRECTION[name] == "low" and b >= a
                ):
                    raise ValueError(f"{phase}.{name} threshold2 must be strictly riskier")

    @classmethod
    def from_frozen_manifest(
        cls, path: str | Path, *, model: str, dataset: str, execution_phase: str,
    ) -> "AdaptiveCurrentStepConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        key = payload.get("calibration_key") or {}
        expected = dict(model=model, dataset=dataset, execution_phase=execution_phase)
        if key != expected:
            raise ValueError(f"current-step calibration key mismatch: {key} != {expected}")
        values = {name: payload[name] for name in cls.__dataclass_fields__
                  if name in payload and name not in expected}
        cfg = cls(**expected, **values)
        cfg.formal_ready()
        return cfg


@dataclass(frozen=True)
class AdaptiveGateDecision:
    action: str
    step_index: int
    monitor_mode: str
    crossed_threshold1: tuple[str, ...] = ()
    crossed_threshold2: tuple[str, ...] = ()
    shadow_warning: bool = False


class AdaptiveCurrentStepGate:
    def __init__(self, config: AdaptiveCurrentStepConfig):
        config.formal_ready()
        self.config = config
        self.reset_for_case()

    def reset_for_case(self) -> None:
        self.dense = False
        self.strong_interventions = 0

    def should_measure(self, step_index: int) -> bool:
        return self.dense or (step_index > 0 and step_index % self.config.initial_monitor_interval == 0)

    def evaluate(self, signal: StepRuntimeSignal) -> AdaptiveGateDecision:
        if not self.should_measure(signal.step_index):
            raise AssertionError("MI probe called outside sparse/dense sampling schedule")
        levels = self.config.phase_thresholds.get(signal.execution_phase)
        if levels is None:
            raise ValueError(f"uncalibrated execution phase: {signal.execution_phase}")
        crossed: list[tuple[str, ...]] = []
        for level in ("threshold1", "threshold2"):
            found = []
            for name, threshold in levels[level].items():
                value = getattr(signal, name)
                if value is None or (name == "entropy_norm" and signal.probe_is_mock):
                    continue
                if (value >= threshold if _DIRECTION[name] == "high" else value <= threshold):
                    found.append(name)
            crossed.append(tuple(found))
        first, second = crossed
        if first:
            self.dense = True  # once escalated, monitor every subsequent accepted step
        if second and self.strong_interventions < self.config.max_strong_interventions:
            action = "intervene_current_step"
        elif second:
            action = "warn_cap_reached"
        elif first:
            action = "dense_monitor"
        else:
            action = "monitor"
        return AdaptiveGateDecision(
            action, signal.step_index, "dense" if self.dense else "sparse",
            first, second, action == "warn_cap_reached",
        )

    def record_intervention(self) -> None:
        if self.strong_interventions >= self.config.max_strong_interventions:
            raise AssertionError("current-step intervention cap exceeded")
        self.strong_interventions += 1


@dataclass(frozen=True)
class CurrentStepL2Record:
    gate_action: str
    trigger_step: int
    monitor_mode: str
    threshold1_signals: tuple[str, ...] = ()
    threshold2_signals: tuple[str, ...] = ()
    mi_doc_ids: tuple[str, ...] = ()
    mi_raw_values: Mapping[str, Any] = field(default_factory=dict)
    skill_ids: tuple[str, ...] = ()
    no_skill_match: bool = False
    redo_feedback: str = ""
    current_step_reexecution_success: bool = False
    corrected_action_generated: bool = False
    corrected_action_executed: bool = False
    original_step_restored: bool = False
    fail_closed_reason: str = ""
    redo_failure_detail: str = ""
    abort_case: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compose_current_step_feedback(
    signal: StepRuntimeSignal, evidence: RedoEvidence, risk_signals: tuple[str, ...],
) -> str:
    if not evidence.automatic_redo_ready:
        raise RuntimeError("current-step MI/skill evidence incomplete")
    skills = "\n".join(
        f"- {row.skill_id}: {row.guidance[:250]}" for row in evidence.skills[:3]
    ) or "- no_skill_match: no entity-compatible frozen skill; do not invent one"
    return (
        "[MIRCA L2: redo ONLY the current action]\n"
        f"Current step: {signal.step_index}; action: {signal.action_content[:600]}\n"
        f"Observation: {signal.observation[:600]}\n"
        f"Phase: {signal.execution_phase}; threshold2 indicators: {', '.join(risk_signals)}.\n"
        f"MI methods: {', '.join(evidence.mi_doc_ids)}\n"
        f"MI interpretation: {evidence.mi_interpretation[:600]}\n"
        f"Relevant frozen skills:\n{skills}\n"
        "Regenerate and execute exactly ONE corrected action for this same step. "
        "Do not select a historical error step or replay earlier actions."
    )


class CurrentStepL2Scheduler:
    """Threshold2 -> MI/skills -> restore this step -> one replacement action."""

    def __init__(
        self, config: AdaptiveCurrentStepConfig,
        evidence_provider: Callable[[StepRuntimeSignal], RedoEvidence],
        redo_executor: Callable[[TransactionalCheckpoint, str], CorrectedExecutionResult],
        continuation_checkpoint_factory: Callable[[], TransactionalCheckpoint],
    ):
        self.gate = AdaptiveCurrentStepGate(config)
        self.evidence_provider = evidence_provider
        self.redo_executor = redo_executor
        self.continuation_checkpoint_factory = continuation_checkpoint_factory

    def reset_for_case(self) -> None:
        self.gate.reset_for_case()

    def should_measure(self, step_index: int) -> bool:
        return self.gate.should_measure(step_index)

    def process_step(
        self, *, signal: StepRuntimeSignal, checkpoint: TransactionalCheckpoint,
    ) -> CurrentStepL2Record:
        if checkpoint.error_step != signal.step_index:
            raise AssertionError("L2 may restore only the current step's pre-action state")
        decision = self.gate.evaluate(signal)
        base = dict(gate_action=decision.action, trigger_step=signal.step_index,
                    monitor_mode=decision.monitor_mode,
                    threshold1_signals=decision.crossed_threshold1,
                    threshold2_signals=decision.crossed_threshold2)
        if decision.action != "intervene_current_step":
            return CurrentStepL2Record(**base)
        try:
            evidence = self.evidence_provider(signal)
        except Exception as exc:
            return CurrentStepL2Record(**{**base, "gate_action": "warn_evidence_unavailable"},
                                       fail_closed_reason=f"evidence_unavailable: {exc}")
        if not evidence.automatic_redo_ready:
            return CurrentStepL2Record(**{**base, "gate_action": "warn_incomplete_evidence"},
                                       fail_closed_reason="incomplete_mi_or_skill_audit")
        audit = evidence.to_audit_dict()
        fields = dict(mi_doc_ids=tuple(audit["mi_doc_ids"]),
                      mi_raw_values=audit["mi_raw_values"],
                      skill_ids=tuple(audit["skill_ids"]),
                      no_skill_match=bool(audit["no_skill_match"]))
        feedback = compose_current_step_feedback(signal, evidence, decision.crossed_threshold2)
        try:
            continuation = self.continuation_checkpoint_factory()
            restore = dict(checkpoint.restore())
        except Exception as exc:
            return CurrentStepL2Record(**{**base, "gate_action": "warn_checkpoint_unavailable"},
                                       **fields, redo_feedback=feedback,
                                       fail_closed_reason=f"checkpoint_unavailable: {exc}")
        required = ("workspace", "conversation", "action_observation", "tool_state", "cursor", "budget")
        if not all(restore.get(name) is True for name in required):
            reverted_state = dict(continuation.restore())
            reverted = all(reverted_state.get(name) is True for name in required)
            return CurrentStepL2Record(**base, **fields, redo_feedback=feedback,
                                       original_step_restored=reverted,
                                       abort_case=not reverted,
                                       fail_closed_reason="current_step_restore_incomplete")
        self.gate.record_intervention()
        try:
            outcome = self.redo_executor(checkpoint, feedback)
        except Exception as exc:
            outcome = CorrectedExecutionResult(validation_evidence=f"redo exception: {exc}")
        success = bool(outcome.current_step_reexecution_success
                       and outcome.corrected_action_generated
                       and outcome.corrected_action_executed)
        restored = False
        if not success:
            restored_state = dict(continuation.restore())
            restored = all(restored_state.get(name) is True for name in required)
        return CurrentStepL2Record(
            **base, **fields, redo_feedback=feedback,
            current_step_reexecution_success=success,
            corrected_action_generated=outcome.corrected_action_generated,
            corrected_action_executed=outcome.corrected_action_executed,
            original_step_restored=restored, abort_case=not success and not restored,
            fail_closed_reason="" if success else "current_step_redo_failed_reverted",
            redo_failure_detail="" if success else outcome.validation_evidence,
        )
