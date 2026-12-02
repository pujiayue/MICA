from pathlib import Path

import pytest

from mica.evaluation.method_contracts import (
    ANALYSIS_METHODS,
    FORMAL_METHODS,
    HISTORICAL_STORAGE_ALIASES,
    LEGACY_ANALYSIS_STORAGE,
    OLD_METHODS,
    get_method_contract,
    validate_new_l1_runtime,
    validate_old_l1_runtime,
)
from scripts.run_formal_mica_online_swe_20260826 import (
    CONTAINER_MODEL_FORWARDERS,
    docker_act_config,
)
from scripts.run_ca_rewind_loop import method_uses_contrastive_memory


def test_new_old_and_analysis_methods_are_disjoint():
    assert set(OLD_METHODS) == {"old_L1", "old_L2", "old_L3"}
    assert set(FORMAL_METHODS) == {
        "L1-AgentTracer", "L1-LLMJudge", "L1-AdaMAST",
        "L2", "L2-AgentTracer", "L2-LLMJudge",
        "L3",
    }
    assert not (set(FORMAL_METHODS) & set(OLD_METHODS))
    assert not (set(FORMAL_METHODS) & set(ANALYSIS_METHODS))
    assert all(row.historical_only for row in OLD_METHODS.values())
    assert {row.paper_layer for row in FORMAL_METHODS.values()} == {"L1", "L2", "L3"}


def test_l3_remains_pre_case_without_a_locator():
    contract = get_method_contract("L3")
    assert contract.execution_phase == "pre_case"
    assert contract.locator_backend is None
    assert not contract.historical_only
    for retired in ("L3-AgentTracer", "L3-LLMJudge"):
        assert get_method_contract(retired).historical_only
        assert get_method_contract(retired).paper_layer is None


def test_canonical_l2_is_online_current_step_without_locator():
    contract = get_method_contract("L2")
    assert contract.execution_phase == "online"
    assert contract.locator_backend is None
    assert "current action" in contract.description
    for retired in ("L2-AgentTracer", "L2-LLMJudge"):
        old = get_method_contract(retired)
        assert old.historical_only
        assert old.retained_analysis


def test_historical_storage_names_resolve_only_to_old_methods():
    assert HISTORICAL_STORAGE_ALIASES == {
        "formal_l1": "old_L1", "formal_l2": "old_L2", "formal_l3": "old_L3"
    }
    assert get_method_contract("formal_l1").method_id == "old_L1"
    assert get_method_contract("formal_l2").method_id == "old_L2"


def test_old_l1_is_the_only_multicandidate_contract():
    validate_old_l1_runtime(
        locator="multi_candidate_mi", skill_top_k=3,
        mi_enabled=True, memory_enabled=False,
    )
    with pytest.raises(ValueError, match="4-6 candidates"):
        validate_old_l1_runtime(
            locator="tracerv2", skill_top_k=3,
            mi_enabled=True, memory_enabled=False,
        )


@pytest.mark.parametrize(
    ("method_id", "locator"),
    [("L1-AgentTracer", "tracerv2"), ("L1-LLMJudge", "llm_judge"), ("L1-AdaMAST", "adamast")],
)
def test_new_l1_variants_differ_only_by_locator(method_id, locator):
    validate_new_l1_runtime(
        method_id=method_id, locator=locator, mi_enabled=True,
        skills_enabled=True, multi_candidate_enabled=False,
        memory_enabled=False,
    )


def test_new_l1_requires_mi_skills_and_forbids_multicandidate():
    with pytest.raises(ValueError, match="forbids MICA multi-candidate"):
        validate_new_l1_runtime(
            method_id="L1-AgentTracer", locator="tracerv2", mi_enabled=True,
            skills_enabled=True, multi_candidate_enabled=True, memory_enabled=False,
        )
    with pytest.raises(ValueError, match="both MI and frozen skills"):
        validate_new_l1_runtime(
            method_id="L1-LLMJudge", locator="llm_judge", mi_enabled=True,
            skills_enabled=False, multi_candidate_enabled=False, memory_enabled=False,
        )


def test_new_l1_does_not_use_contrastive_memory():
    for method in ("old_L1", "L1-AgentTracer", "L1-LLMJudge", "L1-AdaMAST"):
        assert not method_uses_contrastive_memory(method)
    assert method_uses_contrastive_memory("analysis_memory_feedback_rewind")


def test_analysis_storage_compatibility_is_unchanged():
    assert set(LEGACY_ANALYSIS_STORAGE) == set(ANALYSIS_METHODS)


def test_run_ca_exposes_new_and_old_contracts():
    from scripts.run_ca_rewind_loop import NEW_L1_LOCATORS

    assert set(NEW_L1_LOCATORS) == {"L1-AgentTracer", "L1-LLMJudge", "L1-AdaMAST"}
    source = (Path(__file__).parents[1] / "scripts/run_ca_rewind_loop.py").read_text()
    assert '"old_L1", *NEW_L1_LOCATORS' in source


def test_new_l1_critical_agent_path_cannot_relocalize():
    source = (
        Path(__file__).parents[1] / "mica/critical_agent/critical_agent.py"
    ).read_text()
    frozen_path = source.split("def analyze_frozen_location(", 1)[1].split(
        "def analyze_candidates(", 1
    )[0]
    assert "_run_analysis_loop(" not in frozen_path
    assert "_check_significance(" not in frozen_path
    assert "_execute_probes(" in frozen_path
    assert "result.error_step_id =" not in frozen_path


def test_new_l1_frozen_analysis_does_not_relocalize():
    source = (
        Path(__file__).parents[1] / "mica/critical_agent/critical_agent.py"
    ).read_text()
    block = source.split("def analyze_frozen_location(", 1)[1].split(
        "def analyze_candidates(", 1
    )[0]
    assert "_run_analysis_loop(" not in block
    assert "_check_significance(" not in block
    assert "candidate" not in block.lower()


def test_old_l2_uses_only_its_explicit_l1_experience_path():
    source = (
        Path(__file__).parents[1] / "scripts/run_formal_mica_online_swe_20260826.py"
    ).read_text()
    assert "library_path=None" in source
    assert "use_contrastive_memory=False" in source


def test_formal_docker_agent_never_uses_host_loopback(monkeypatch):
    monkeypatch.setitem(
        CONTAINER_MODEL_FORWARDERS, 8010, "http://model-forwarder.example:18111/v1"
    )
    config = {"llm": {"act_agent": {
        "base_url": "http://localhost:8010/v1", "api_key": "token-mica",
    }}}
    act = docker_act_config(config)
    assert act["base_url"] == "http://model-forwarder.example:18111/v1"

    config["llm"]["act_agent"]["base_url"] = "http://127.0.0.1:9999/v1"
    with pytest.raises(RuntimeError, match="no audited container forwarder"):
        docker_act_config(config)
