"""Canonical identities and fail-closed runtime contracts for MIRCA methods.

Use paper names for display. Keep storage keys stable for frozen artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ExecutionPhase = Literal["post_failure", "online", "composed", "pre_case"]
LocatorBackend = Literal["agenttracer", "llm_judge", "adamast"]

NEW_L1_LOCATORS: dict[str, str] = {
    "L1-AgentTracer": "agentracer",
    "L1-LLMJudge": "llm_judge",
    "L1-AdaMAST": "adamast",
}


@dataclass(frozen=True)
class MethodContract:
    method_id: str
    display_name: str
    execution_phase: ExecutionPhase
    description: str
    paper_layer: str | None = None
    locator_backend: LocatorBackend | None = None
    retained_analysis: bool = False
    historical_only: bool = False
    entrypoint: str = ""


OLD_METHODS: dict[str, MethodContract] = {
    "old_L1": MethodContract(
        method_id="old_L1",
        display_name="old_L1",
        paper_layer="old_L1",
        execution_phase="post_failure",
        historical_only=True,
        entrypoint="scripts/run_ca_rewind_loop.py",
        description=(
            "Historical 4-6-candidate localization, per-candidate MI/skill "
            "analysis, candidate scoring/re-ranking, and rewind."
        ),
    ),
    "old_L2": MethodContract(
        method_id="old_L2",
        display_name="old_L2",
        paper_layer="old_L2",
        execution_phase="online",
        historical_only=True,
        entrypoint="scripts/run_formal_mica_online_swe_20260826.py",
        description=(
            "Historical single-entropy-threshold gate and current-step rollback "
            "with the legacy rerun_success metric."
        ),
    ),
    "old_L3": MethodContract(
        method_id="old_L3",
        display_name="old_L3",
        paper_layer="old_L3",
        execution_phase="pre_case",
        historical_only=True,
        entrypoint="scripts/run_formal_mica_online_swe_20260826.py",
        description="Historical pre-case frozen-experience injection implementation.",
    ),
}


def _l1(method_id: str, backend: LocatorBackend) -> MethodContract:
    locator = {"agenttracer": "AgenTracer", "llm_judge": "LLM-as-Judge",
               "adamast": "AdaMAST-inspired taxonomy checkpoint"}[backend]
    return MethodContract(
        method_id=method_id,
        display_name={"agenttracer":"AgenTracer+MRR", "llm_judge":"LLM-as-Judge+MRR",
                      "adamast":"AdaMAST+MRR"}[backend],
        paper_layer="L1",
        locator_backend=backend,
        execution_phase="post_failure",
        entrypoint="scripts/run_ca_rewind_loop.py",
        description=(
            f"{locator} independently localizes one final error step; the "
            "immutable localization is then enriched with step-local MI evidence "
            "and frozen validated skills only to guide transactional redo."
        ),
    )


def _l2(method_id: str, backend: LocatorBackend) -> MethodContract:
    locator = "AgentTracer Window Localization" if backend == "agenttracer" else (
        "LLM-as-Judge Window Localization"
    )
    return MethodContract(
        method_id=method_id,
        display_name=method_id,
        paper_layer="L2",
        locator_backend=backend,
        execution_phase="online",
        retained_analysis=True,
        historical_only=True,
        entrypoint="mirca.evaluation.new_method_entry.NewOnlineExperimentEntry",
        description=(
            f"Frozen locator-based L2 protocol: Sequential Multi-MI Monitoring + {locator} + "
            "MI/Skills-guided Transactional Redo. Retained for prior results, not the "
            "current adaptive current-step L2 algorithm."
        ),
    )


FORMAL_METHODS: dict[str, MethodContract] = {
    "L1-AgentTracer": _l1("L1-AgentTracer", "agenttracer"),
    "L1-LLMJudge": _l1("L1-LLMJudge", "llm_judge"),
    "L1-AdaMAST": _l1("L1-AdaMAST", "adamast"),
    "L2-AgentTracer": _l2("L2-AgentTracer", "agenttracer"),
    "L2-LLMJudge": _l2("L2-LLMJudge", "llm_judge"),
    "L2": MethodContract(
        method_id="L2", display_name="L2", paper_layer="L2",
        execution_phase="online", locator_backend=None,
        entrypoint="scripts/run_new_l2_swe_lite.py",
        description=(
            "Frozen two-threshold adaptive MI monitor: sample every five actions, "
            "switch permanently to every-action monitoring at threshold1, and at "
            "threshold2 use MI and frozen skills to redo only the current action. "
            "No AgentTracer/LLMJudge locator or historical-step replay."
        ),
    ),
    "L3": MethodContract(
        method_id="L3", display_name="VEP", paper_layer="L3",
        execution_phase="pre_case",
        entrypoint="scripts/run_vep.py",
        description=(
            "Inject the full frozen library of MRR "
            "experience once before the case; no online MI, locator, or rewind. "
            "Historical old_L3 results remain separate."
        ),
    ),
}

RETIRED_COMPOSED_METHODS: dict[str, MethodContract] = {
    # Retain mistaken composed identities for audit only. They are NOT the
    # user-confirmed L3 algorithm and cannot enter formal L3 result tables.
    "L3-AgentTracer": MethodContract(
        method_id="L3-AgentTracer",
        display_name="L3-AgentTracer",
        historical_only=True,
        retained_analysis=True,
        locator_backend="agenttracer",
        execution_phase="composed",
        entrypoint="mirca.evaluation.new_method_entry.NewOnlineExperimentEntry",
        description=(
            "L2-AgentTracer followed, only after failed terminal validation, by "
            "one L1-AgentTracer recovery on the final failed trajectory."
        ),
    ),
    "L3-LLMJudge": MethodContract(
        method_id="L3-LLMJudge",
        display_name="L3-LLMJudge",
        historical_only=True,
        retained_analysis=True,
        locator_backend="llm_judge",
        execution_phase="composed",
        entrypoint="mirca.evaluation.new_method_entry.NewOnlineExperimentEntry",
        description=(
            "L2-LLMJudge followed, only after failed terminal validation, by "
            "one L1-LLMJudge recovery on the final failed trajectory."
        ),
    ),
}


ANALYSIS_METHODS: dict[str, MethodContract] = {
    "analysis_direct_feedback_rewind": MethodContract(
        method_id="analysis_direct_feedback_rewind",
        display_name="Direct-Feedback Rewind",
        execution_phase="post_failure",
        retained_analysis=True,
        description="Single-step direct-LLM localization and feedback without MI.",
    ),
    "analysis_mi_feedback_rewind": MethodContract(
        method_id="analysis_mi_feedback_rewind",
        display_name="MI-Feedback Rewind",
        execution_phase="post_failure",
        retained_analysis=True,
        description="Single-step direct-LLM localization followed by MI feedback.",
    ),
    "analysis_memory_feedback_rewind": MethodContract(
        method_id="analysis_memory_feedback_rewind",
        display_name="Memory-MI Rewind",
        execution_phase="post_failure",
        retained_analysis=True,
        description="MI post-failure rewind augmented with train-only success memory.",
    ),
}


LEGACY_ANALYSIS_STORAGE: dict[str, str] = {
    "analysis_direct_feedback_rewind": "mica_l1",
    "analysis_mi_feedback_rewind": "mica_l2",
    "analysis_memory_feedback_rewind": "mica_l3",
}

HISTORICAL_STORAGE_ALIASES: dict[str, str] = {
    "formal_l1": "old_L1",
    "formal_l2": "old_L2",
    "formal_l3": "old_L3",
}


def get_method_contract(method_id: str) -> MethodContract:
    names = {m.display_name: m.method_id for m in FORMAL_METHODS.values()}
    canonical = names.get(method_id, HISTORICAL_STORAGE_ALIASES.get(method_id, method_id))
    try:
        return (FORMAL_METHODS | OLD_METHODS | ANALYSIS_METHODS | RETIRED_COMPOSED_METHODS)[canonical]
    except KeyError as exc:
        raise ValueError(f"unknown MIRCA method contract: {method_id}") from exc


def validate_old_l1_runtime(
    *, locator: str, skill_top_k: int, mi_enabled: bool, memory_enabled: bool
) -> None:
    """Keep the multi-candidate algorithm callable only as ``old_L1``."""
    errors: list[str] = []
    if locator != "multi_candidate_mi":
        errors.append("old_L1 locator must be multi_candidate_mi (4-6 candidates)")
    if skill_top_k != 3:
        errors.append("old_L1 frozen FAISS retrieval must use top_k=3")
    if not mi_enabled:
        errors.append("old_L1 requires MI candidate analysis")
    if memory_enabled:
        errors.append("old_L1 must not consume cross-case success memory")
    if errors:
        raise ValueError("invalid old_L1 contract: " + "; ".join(errors))


def validate_new_l1_runtime(
    *, method_id: str, locator: str, mi_enabled: bool, skills_enabled: bool,
    multi_candidate_enabled: bool, memory_enabled: bool,
) -> None:
    """Reject every localization/enrichment coupling forbidden by new L1."""
    contract = get_method_contract(method_id)
    if contract.paper_layer != "L1" or contract.historical_only:
        raise ValueError(f"{method_id} is not a new L1 contract")
    expected = NEW_L1_LOCATORS[method_id]
    errors: list[str] = []
    if locator != expected:
        errors.append(f"locator must be {expected}")
    if not mi_enabled or not skills_enabled:
        errors.append("new L1 requires both MI and frozen skills")
    if multi_candidate_enabled:
        errors.append("new L1 forbids MIRCA multi-candidate generation/scoring")
    if not memory_enabled:
        errors.append("new L1 requires frozen training memory")
    if errors:
        raise ValueError(f"invalid {method_id} contract: " + "; ".join(errors))


# Backward-compatible import for historical scripts. New launchers must call
# ``validate_new_l1_runtime``.
validate_formal_l1_runtime = validate_old_l1_runtime
