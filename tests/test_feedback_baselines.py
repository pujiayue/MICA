from types import SimpleNamespace

import pytest

from mirca.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mirca.evaluation.feedback_baselines import (
    HistoricalDirectProvider,
    LLMJudgeFeedbackProvider,
    build_feedback_provider,
    same_model_feedback_config,
)
from mirca.error_locator.tracerv2_locator import TracerV2Locator
from mirca.critical_agent.critical_agent import AnalysisResult
from scripts.run_ca_rewind_loop import (
    build_replay_engine,
    load_task_metadata,
    prepare_workspace,
    process_one,
    validate_trajectory_repository,
)


def _meta() -> TrajectoryMeta:
    return TrajectoryMeta(
        trajectory_id="traj-1",
        task_id="org__repo-1",
        task_description="Fix the failing parser test.",
        benchmark="swebench",
        started_at="2026-07-30T00:00:00Z",
        success=False,
        model="Qwen3.6-35B-A3B",
    )


def _steps() -> list[TrajectoryStep]:
    return [
        TrajectoryStep.create(1, "terminal", "inspect parser.py", "file contents"),
        TrajectoryStep.create(2, "file_editor", "edit unrelated.py", "edit applied"),
    ]


def test_production_metadata_path_is_independent_of_cwd(monkeypatch, tmp_path):
    import scripts.run_ca_rewind_loop as runner
    (tmp_path / "data").mkdir()
    (tmp_path / "data/swebench_lite_tasks.json").write_text(
        '[{"instance_id":"fixture__pkg-1","base_commit":"abc"}]')
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path / "data")
    assert load_task_metadata()["fixture__pkg-1"]["base_commit"] == "abc"


def test_rewind_refuses_empty_non_repository_workspace():
    with pytest.raises(ValueError, match="repo/base_commit are required"):
        prepare_workspace("", "", instance_id="fixture__pkg-1")


def test_rewind_iteration_budget_matches_baseline_and_override():
    cfg = {
        "llm": {
            "act_agent": {
                "act_max_iterations": 500,
                "top_p": 0.95,
                "top_k": None,
                "condenser_enabled": True,
                "condenser_max_size": 240,
                "condenser_keep_first": 2,
            }
        }
    }
    replay_config = build_replay_engine(cfg).config
    assert replay_config["max_iteration_per_run"] == 500
    assert replay_config["top_p"] == 0.95
    assert replay_config["top_k"] is None
    assert replay_config["condenser_enabled"] is True
    assert replay_config["condenser_max_size"] == 240
    assert replay_config["condenser_keep_first"] == 2
    assert (
        build_replay_engine(cfg, act_max_iterations=321)
        .config["max_iteration_per_run"]
        == 321
    )


def test_repository_validator_accepts_workspace_root_files_and_directories():
    meta = _meta()
    steps = [
        TrajectoryStep.create(
            1,
            "terminal",
            "cat /workspace/workspace_test.py",
            "read /workspace/data/example.json",
        )
    ]
    validate_trajectory_repository(
        meta,
        steps,
        {"repo": "org/repo"},
        {"repo", "demo", "other"},
    )


def test_repository_validator_rejects_explicit_other_known_repository():
    meta = _meta()
    steps = [
        TrajectoryStep.create(
            1,
            "terminal",
            "cat /workspace/other/other/core.py",
            "wrong repository",
        )
    ]
    with pytest.raises(ValueError, match="trajectory repository mismatch"):
        validate_trajectory_repository(
            meta,
            steps,
            {"repo": "org/repo"},
            {"repo", "demo", "other"},
        )


class _FakeCompletions:
    def create(self, **kwargs):
        assert kwargs["model"] == "Qwen3.6-35B-A3B"
        assert kwargs["reasoning_effort"] == "low"
        response_format = kwargs["response_format"]
        assert response_format["type"] == "json_schema"
        schema = response_format["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["properties"]["critique"]["maxLength"] == 800
        assert schema["properties"]["recommendation"]["maxLength"] == 800
        content = (
            '{"verdict":"needs_revision","mistake_step":2,"confidence":0.9,'
            '"critique":"The edit targets an unrelated module.",'
            '"recommendation":"Patch parser.py and run the parser test."}'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())


class _TruncatedJudgeCompletions:
    def create(self, **kwargs):
        assert kwargs["response_format"]["type"] == "json_schema"
        content = (
            '{"verdict":"needs_revision","mistake_step":2,"confidence":0.8,'
            '"critique":"The agent edited unrelated.py instead of parser.py and '
            "the response was truncated before the recommendation"
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _TruncatedJudgeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_TruncatedJudgeCompletions())


class _InvalidTracerCompletions:
    def create(self, **kwargs):
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["response_format"] == {"type": "json_object"}
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not-json"))]
        )


class _InvalidTracerClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_InvalidTracerCompletions())


class _FakeTracer:
    def locate(self, meta, steps):
        return SimpleNamespace(
            mistake_step_id=steps[1].step_id,
            mistake_step_index=2,
            mistake_reason="The agent edited the wrong file.",
            raw_output='{"mistake_step":2}',
        )


def test_same_model_config_strips_only_openai_provider_prefix():
    cfg = same_model_feedback_config(
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
            "api_key": "token",
        }
    )
    assert cfg["model"] == "Qwen3.6-35B-A3B"
    assert cfg["base_url"] == "http://localhost:8010/v1"
    assert cfg["reasoning_effort"] == "low"
    assert cfg["temperature"] == 0.0


def test_llm_judge_is_forced_to_act_model_and_endpoint():
    act = {
        "model": "openai/Qwen3.6-35B-A3B",
        "base_url": "http://localhost:8010/v1",
    }
    with pytest.raises(ValueError, match="must match Act Agent"):
        LLMJudgeFeedbackProvider(
            act,
            {"model": "stronger-model", "base_url": "http://localhost:8010/v1"},
            client=_FakeClient(),
        )
    with pytest.raises(ValueError, match="endpoint must match"):
        LLMJudgeFeedbackProvider(
            act,
            {"model": "Qwen3.6-35B-A3B", "base_url": "http://other:8000/v1"},
            client=_FakeClient(),
        )


def test_llm_judge_returns_actionable_rewind_target():
    provider = LLMJudgeFeedbackProvider.from_act_config(
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        },
        client=_FakeClient(),
    )
    result = provider.analyze(_meta(), _steps())
    assert result.provider == "llm_as_judge"
    assert result.error_step_index == 2
    assert result.confidence == 0.9
    assert "Patch parser.py" in result.feedback


def test_llm_judge_same_model_binding_preserves_nested_openai_model_namespace():
    provider = LLMJudgeFeedbackProvider.from_act_config(
        {
            "model": "openai/openai/gpt-oss-20b",
            "base_url": "http://localhost:9562/v1",
        },
        client=_FakeClient(),
    )
    assert provider.model == "openai/gpt-oss-20b"
    assert provider.config["model"] == "openai/gpt-oss-20b"


def test_llm_judge_rejects_token_truncated_json():
    provider = LLMJudgeFeedbackProvider.from_act_config(
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        },
        client=_TruncatedJudgeClient(),
    )
    with pytest.raises(ValueError,match="incomplete JSON"):
        provider.analyze(_meta(),_steps())


def test_agentracer_provider_does_not_construct_critical_agent():
    steps = _steps()
    provider = HistoricalDirectProvider(
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        },
        locator=_FakeTracer(),
    )
    result = provider.analyze(_meta(), steps)
    assert result.provider == "agenttracer_v2"
    assert result.error_step_id == steps[1].step_id
    assert "edited the wrong file" in result.feedback


def test_tracerv2_fallback_preserves_last_raw_output():
    locator = TracerV2Locator(
        {
            "model": "Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        }
    )
    locator._client = _InvalidTracerClient()
    result = locator.locate(_meta(), _steps(), max_retries=1)
    assert result.mistake_step_index == 2
    assert result.raw_output == "not-json"


def test_feedback_rewind_dry_run_never_needs_critical_agent(tmp_path):
    steps = _steps()
    provider = HistoricalDirectProvider(
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        },
        locator=_FakeTracer(),
    )
    result = process_one(
        traj_path=tmp_path / "unused.jsonl",
        meta=_meta(),
        steps=steps,
        ca=None,
        locator=None,
        replay_engine=None,
        dry_run=True,
        max_rounds=3,
        output_root=tmp_path,
        task_meta=None,
        feedback_provider=provider,
    )
    assert result.feedback_method == "agenttracer_v2"
    assert result.feedback_model == "Qwen3.6-35B-A3B"
    assert len(result.rounds) == 1
    assert "AgentTracer-v2" in result.rounds[0].ca_feedback


def test_new_l1_reuses_pure_localization_and_only_changes_bounded_feedback(tmp_path):
    steps = _steps()

    class LocatorMustNotRun:
        def locate(self, *_args, **_kwargs):
            raise AssertionError("paired new L1 must not call the locator")

    calibration = {
        "frozen": True, "calibration_split": "train_dev",
        "heldout_test_observation_count": 0,
        "phase_thresholds": {
            "edit": {
                "entropy_threshold": 0.90,
                "top1_probability_threshold": 0.18,
                "top1_top2_margin_threshold": 0.03,
                "goal_alignment_threshold": 0.40,
            }
        },
    }

    class FakeCA:
        def analyze_frozen_location(self, **kwargs):
            assert kwargs["error_step_id"] == steps[1].step_id
            assert kwargs["mi_calibration"] == calibration
            return AnalysisResult(
                trajectory_id="traj-1", error_step_id=steps[1].step_id,
                predicted_step_id=steps[1].step_id,
                predicted_error_type="goal_drift",
                mechanism_explanation="FULL_MI_AUDIT_ONLY_" + "x" * 2000,
                quantitative_evidence=[], confidence=0.0, skill_used=None,
                skill_decision="FROZEN_REDO_GUIDANCE",
                probe_results={"get_logits_entropy": {
                    "entropy_norm": 0.95, "top1_prob": 0.12,
                    "top1_top2_margin": 0.01, "_source": "real",
                }},
                retrieved_skill_ids=[], retrieved_skill_scores=[],
                mi_doc_ids=["MI-1"], skill_retrieval_ran=True,
                skill_query=(
                    "Task description: Fix the failing parser test.\n"
                    "Repository/file/API entities: parser.py Parser.parse\n"
                    "Error signature: assertion failed"
                ),
                locator_step_frozen=True, execution_phase="edit",
                mi_calibration=calibration, skill_min_similarity=0.42,
            )

        def generate_act_feedback(self, *_args, **_kwargs):
            return "inspect parser.py, make the smallest correction, and run the focused test " * 20

    diagnosis = {
        "task_id": "org__repo-1", "trajectory_id": "traj-1",
        "feedback_method": "agentracer_pair_v1",
        "error_step_id": steps[1].step_id, "error_step_index": 2,
        "error_type": "goal_drift", "locate_reason": "edited the wrong file",
        "rounds": [{"error_step_id": steps[1].step_id,
                    "ca_feedback": "PURE_FROZEN_LOCATOR_FEEDBACK"}],
        "_diagnostic_source": "/frozen/agenttracer.jsonl",
    }
    result = process_one(
        traj_path=tmp_path / "unused.jsonl", meta=_meta(), steps=steps,
        ca=FakeCA(), locator=LocatorMustNotRun(), replay_engine=None,
        dry_run=True, max_rounds=3, output_root=tmp_path,
        task_meta=None, no_skill_evol=True,
        method_contract="L1-AgentTracer",
        localization_artifact_root=tmp_path / "localizations",
        frozen_localization_diagnosis=diagnosis,
        mi_calibration=calibration, skill_min_similarity=0.42,
    )
    assert result.localization_reused
    assert result.localization_source == "/frozen/agenttracer.jsonl"
    assert result.error_step_index == 2
    assert result.localization_result["locator_feedback"] == "PURE_FROZEN_LOCATOR_FEEDBACK"
    assert result.error is None, result.error
    assert result.redo_evidence_audit["no_skill_match"] is True
    assert "FULL_MI_AUDIT_ONLY" in result.redo_evidence_audit["mi_interpretation"]
    assert "FULL_MI_AUDIT_ONLY" not in result.rounds[0].ca_feedback
    assert "no_skill_match" in result.rounds[0].ca_feedback
    assert result.act_feedback_chars <= 6000
    assert result.rounds[0].ca_feedback.startswith("PURE_FROZEN_LOCATOR_FEEDBACK")


def test_new_l1_without_pure_localization_fails_before_locator(tmp_path):
    class LocatorMustNotRun:
        def locate(self, *_args, **_kwargs):
            raise AssertionError("new L1 called the locator")

    result = process_one(
        traj_path=tmp_path / "unused.jsonl", meta=_meta(), steps=_steps(),
        ca=None, locator=LocatorMustNotRun(), replay_engine=None,
        dry_run=True, max_rounds=3, output_root=tmp_path,
        task_meta=None, method_contract="L1-AgentTracer",
        localization_artifact_root=tmp_path / "localizations",
        frozen_localization_diagnosis=None,
    )
    assert result.ca_analysis_failed
    assert "frozen pure-method localization" in (result.error or "")
    assert "new L1 called the locator" not in (result.error or "")


def test_cli_method_spelling_builds_agenttracer_provider():
    provider = build_feedback_provider(
        "agenttracer",
        {
            "model": "openai/Qwen3.6-35B-A3B",
            "base_url": "http://localhost:8010/v1",
        },
        attribution_config={"mode":"proxy","model":"tiny","base_url":"http://localhost/v1"},
    )
    assert provider.name == "agentracer_pair_v1"
    assert provider.model == "tiny"
