"""Successful multi-candidate training must produce an auditable skill commit."""

import pytest

from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mica.critical_agent.critical_agent import AnalysisResult, CriticalAgent
from mica.critical_agent.skill_manager import SkillManager


class _NoMIDocLibrary:
    def select_for_context(self, *args, **kwargs):
        return []


class _NoProbeRegistry:
    def get_tool_definitions(self):
        return []


class _SkillsIndex:
    def get_index_content(self, level=1):
        return "# Skills Index"

    def get_skill(self, _skill_id):
        return None

    def covers_error_type(self, _error_type):
        return True


def _multi_candidate_agent(monkeypatch, decision):
    meta = TrajectoryMeta(
        trajectory_id="traj-1",
        task_id="case-1",
        task_description="repair the failing case",
        benchmark="swe_bench",
        started_at="now",
        total_steps=1,
    )
    step = TrajectoryStep(
        step_id="step-1",
        step_index=1,
        timestamp="now",
        action_type="run",
        action_content="pytest",
        observation="one assertion failed",
    )
    monkeypatch.setattr(
        "mica.critical_agent.critical_agent.TrajectoryRecorder.load",
        lambda _path: (meta, [step]),
    )

    agent = object.__new__(CriticalAgent)
    agent._skill_retrieval_top_k = 0
    agent._frozen_skill_retriever = None
    agent._mi_lib = _NoMIDocLibrary()
    agent.probes = _NoProbeRegistry()
    agent.memory = None
    agent.skills = _SkillsIndex()
    agent._select_probes_by_error_type = lambda *_args: []
    agent._execute_probes = lambda *_args: {}
    agent._format_contrastive = lambda *_args: ""
    agent._run_analysis = lambda *_args, **_kwargs: "mechanism report"
    agent._check_significance = lambda _report: {
        "is_significant": True,
        "identified_step_id": "step-1",
        "error_type": "wrong_tool_call",
        "quantitative_evidence": ["direct evidence"],
        "confidence": 0.9,
    }
    agent._get_step_context = lambda *_args: "pytest failed"
    agent._check_skill_applicability = lambda *_args, **_kwargs: decision
    return agent


def test_training_multi_candidate_uses_real_skill_decision(monkeypatch):
    agent = _multi_candidate_agent(
        monkeypatch,
        {
            "decision": "UPDATE",
            "applicable_skill_id": "skill_001_existing",
            "reasoning": "extend the existing diagnostic procedure",
        },
    )

    result = agent.analyze_candidates(
        "trajectory.jsonl",
        [{
            "step_id": "step-1",
            "step_index": 1,
            "error_type": "wrong_tool_call",
            "reason": "the test command targets the wrong scope",
            "confidence": 0.8,
        }],
        training_mode=True,
    )

    assert result.skill_decision == "UPDATE"
    assert result.skill_used == "skill_001_existing"
    assert result.mi_doc_ids == []


def test_training_multi_candidate_rejects_synthetic_decision(monkeypatch):
    agent = _multi_candidate_agent(
        monkeypatch,
        {
            "decision": "MULTI_CANDIDATE",
            "applicable_skill_id": "MI-01",
            "reasoning": "not a skill-library decision",
        },
    )

    with pytest.raises(RuntimeError, match="TRAINING_SKILL_PROPOSAL_INVALID"):
        agent.analyze_candidates(
            "trajectory.jsonl",
            [{"step_id": "step-1", "error_type": "other"}],
            training_mode=True,
        )


def test_successful_add_commit_returns_skill_id_and_provenance(tmp_path):
    agent = object.__new__(CriticalAgent)
    agent.skills = SkillManager(str(tmp_path / "skills"))
    agent._summarize_new_skill = lambda *_args: {
        "skill_name": "new_recovery_pattern",
        "applicable_error_types": ["wrong_tool_call"],
        "analysis_procedure": "Compare the invoked test scope to the target failure.",
        "tool_calls": [],
        "success_criteria": "The intended failing test is reproduced.",
    }
    analysis = AnalysisResult(
        trajectory_id="traj-1",
        error_step_id="step-1",
        predicted_step_id="step-1",
        predicted_error_type="wrong_tool_call",
        mechanism_explanation="The test command selected the wrong scope.",
        quantitative_evidence=[],
        confidence=0.9,
        skill_used=None,
        skill_decision="ADD",
        skill_reasoning="No existing skill covers this error type.",
    )
    source_case = {
        "task_id": "case-1",
        "source_trajectory_path": "/evidence/case-1.jsonl",
        "source_trajectory_sha256": "abc123",
    }

    committed = agent.commit_training_outcome(
        analysis,
        recovered=True,
        observation="official recovery passed",
        source_case=source_case,
    )

    assert committed["decision"] == "ADD"
    assert committed["skill_id"]
    saved = agent.skills.get_skill(committed["skill_id"])
    assert saved is not None
    assert saved.source_cases == [{**source_case, "training_event": "ADD"}]


def test_successful_recovery_cannot_skip_commit():
    agent = object.__new__(CriticalAgent)
    analysis = AnalysisResult(
        trajectory_id="traj-1",
        error_step_id="step-1",
        predicted_step_id="step-1",
        predicted_error_type="other",
        mechanism_explanation="report",
        quantitative_evidence=[],
        confidence=0.5,
        skill_used="MI-01",
        skill_decision="MULTI_CANDIDATE",
    )

    with pytest.raises(ValueError, match="unsupported recovered training skill decision"):
        agent.commit_training_outcome(analysis, recovered=True)


def test_skill_check_normalizes_nope_without_skill_id_to_add():
    class _Response:
        choices = [type("Choice", (), {
            "message": type("Message", (), {
                "content": (
                    '{"decision":"NOPE","applicable_skill_id":null,'
                    '"reasoning":"no existing skill applies"}'
                )
            })()
        })()]

    agent = object.__new__(CriticalAgent)
    agent.skills = _SkillsIndex()
    agent._client = type("Client", (), {
        "chat": type("Chat", (), {
            "completions": type("Completions", (), {
                "create": staticmethod(lambda **_kwargs: _Response())
            })()
        })()
    })()
    agent.config = {"model": "test-model"}
    meta = type("Meta", (), {"benchmark": "swe_bench"})()

    result = agent._check_skill_applicability(
        meta,
        "Step 3: searched the wrong file",
        "# Skills Index",
        error_type="context_ignorance",
    )

    assert result["decision"] == "ADD"
    assert result["applicable_skill_id"] is None
    assert result["triggered_by_error_type"] == "context_ignorance"
