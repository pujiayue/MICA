"""Fail-closed experiment entry for the 2026-09-17 online MIRCA methods."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from mirca.evaluation.localized_redo import (
    FrozenLocalizationResult,
    RedoEvidence,
    persist_frozen_localization,
)
from mirca.evaluation.method_contracts import get_method_contract
from mirca.evaluation.three_layer_scheduler import (
    CorrectedExecutionResult,
    MultiSignalGateConfig,
    TransactionalCheckpoint,
    TransactionalL2Scheduler,
    WindowLocalizationRequest,
    validate_new_l1_knowledge_manifest,
)


def _load_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("new L2/L3 select JSON must be a list")
        result = [str(value) for value in payload]
    else:
        result = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not result or len(result) != len(set(result)):
        raise ValueError("new L2/L3 select must be nonempty and unique")
    return result


@dataclass(frozen=True)
class NewOnlineExperimentEntry:
    """Validated factory used by SWE/HybridGym benchmark launchers.

    It does not own a benchmark transport. Its job is to reject an unresolved
    split, an unapproved knowledge library, or test-tuned thresholds. Locator
    artifacts apply only to the retained locator-based L2 variants, never to
    the canonical adaptive current-step L2.
    """

    method_id: str
    model: str
    dataset: str
    execution_phase: str
    select_path: Path
    expected_all_test_count: int
    gate_calibration_path: Path
    knowledge_library_path: Path
    knowledge_manifest_path: Path
    localization_artifact_root: Path

    def validate(self) -> dict[str, Any]:
        contract = get_method_contract(self.method_id)
        if contract.paper_layer != "L2" or contract.historical_only:
            raise ValueError(f"{self.method_id} is not a new online MIRCA method")
        selected = _load_ids(self.select_path)
        if len(selected) != self.expected_all_test_count:
            raise ValueError(
                "new L2/L3 requires prospective all-test selection: "
                f"expected={self.expected_all_test_count}, got={len(selected)}"
            )
        knowledge = validate_new_l1_knowledge_manifest(
            self.knowledge_library_path, self.knowledge_manifest_path
        )
        if self.method_id == "L2":
            from mirca.evaluation.adaptive_current_step_l2 import AdaptiveCurrentStepConfig
            gate = AdaptiveCurrentStepConfig.from_frozen_manifest(
                self.gate_calibration_path, model=self.model,
                dataset=self.dataset, execution_phase=self.execution_phase,
            )
        else:
            gate = MultiSignalGateConfig.from_frozen_manifest(
                self.gate_calibration_path, model=self.model,
                dataset=self.dataset, execution_phase=self.execution_phase,
            )
        if self.method_id != "L2":
            self.localization_artifact_root.mkdir(parents=True, exist_ok=True)
        return {
            "method": asdict(contract),
            "selected_count": len(selected),
            "prospective_all_test": True,
            "gate": asdict(gate),
            "knowledge": knowledge,
            "localization_artifact_root": (
                None if self.method_id == "L2"
                else str(self.localization_artifact_root)
            ),
        }

    def build_scheduler(
        self,
        *,
        locator: Callable[[WindowLocalizationRequest], FrozenLocalizationResult],
        evidence_provider: Callable[
            [FrozenLocalizationResult, WindowLocalizationRequest], RedoEvidence
        ],
        redo_executor: Callable[
            [TransactionalCheckpoint, str], CorrectedExecutionResult
        ],
        continuation_checkpoint_factory=None,
    ) -> TransactionalL2Scheduler:
        protocol = self.validate()
        backend = protocol["method"]["locator_backend"]

        def record(localization: FrozenLocalizationResult) -> None:
            filename = (
                f"{localization.trajectory_digest[:20]}-"
                f"{localization.locator_backend}-"
                f"{localization.error_step or 'abstain'}.json"
            )
            persist_frozen_localization(
                self.localization_artifact_root / filename, localization
            )

        return TransactionalL2Scheduler(
            MultiSignalGateConfig(**protocol["gate"]),
            locator_backend=str(backend),
            locator=locator,
            evidence_provider=evidence_provider,
            redo_executor=redo_executor,
            localization_recorder=record,
            continuation_checkpoint_factory=continuation_checkpoint_factory,
        )
