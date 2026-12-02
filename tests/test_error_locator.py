"""Unit tests for ErrorLocatorAgent and LocationLoop (no GPU, no real LLM, no OpenHands SDK)."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

from mica.act_agent.trajectory_recorder import (
    TrajectoryMeta,
    TrajectoryRecorder,
    TrajectoryStep,
)
from mica.act_agent.replay_engine import ReplayResult
from mica.error_locator.error_locator import (
    ERROR_CATEGORIES,
    ErrorLocatorAgent,
    LocationResult,
)
from mica.error_locator.location_loop import LocationLoop, LocationLoopResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def locator_config():
    return {
        "model": "openai/qwen3-test",
        "base_url": "http://localhost:9999/v1",
        "api_key": "test-key",
        "max_tokens": 512,
    }


@pytest.fixture
def replay_config():
    return {
        "model": "openai/qwen3-test",
        "base_url": "http://localhost:9999/v1",
        "api_key": "test-key",
    }


@pytest.fixture
def sample_meta():
    return TrajectoryMeta(
        trajectory_id="traj-test-001",
        task_id="task-001",
        task_description="Fix a bug in utils.py",
        benchmark="swebench_lite",
        started_at="2026-01-01T00:00:00+00:00",
        success=False,
    )


@pytest.fixture
def sample_steps():
    steps = []
    actions = [
        ("CmdRunAction", "cat utils.py", "def sort(d): return sorted(d)"),
        ("FileEditAction", "replace wrong function", "Error: pattern not found"),
        ("CmdRunAction", "pytest tests/", "FAILED: 3 errors"),
        ("FileEditAction", "try another fix", "Success: file updated"),
        ("CmdRunAction", "pytest tests/", "FAILED: 1 error"),
    ]
    for i, (atype, content, obs) in enumerate(actions, start=1):
        step = TrajectoryStep.create(
            step_index=i,
            action_type=atype,
            action_content=content,
            observation=obs,
        )
        steps.append(step)
    return steps


@pytest.fixture
def failed_trajectory(tmp_path, sample_meta, sample_steps):
    traj_path = tmp_path / "traj_failed.jsonl"
    recorder = TrajectoryRecorder(traj_path)
    recorder.start(
        trajectory_id=sample_meta.trajectory_id,
        task_id=sample_meta.task_id,
        task_description=sample_meta.task_description,
        benchmark=sample_meta.benchmark,
        model="qwen3",
    )
    for step in sample_steps:
        recorder.record_step(step)
    recorder.finish(success=False)
    return str(traj_path)


def _make_llm_response(content: str) -> MagicMock:
    """Build a mock OpenAI ChatCompletion response."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _json_response(candidate_step_id: int, category: str = "wrong_tool_call") -> str:
    return json.dumps({
        "candidate_step_id": candidate_step_id,
        "confidence": 0.85,
        "failure_hypothesis": f"Step {candidate_step_id} used wrong approach",
        "error_category": category,
        "reasoning": "Detailed reasoning here.",
    })


# ---------------------------------------------------------------------------
# ErrorLocatorAgent — _extract_json
# ---------------------------------------------------------------------------


class TestExtractJson:
    def test_plain_json(self):
        raw = json.dumps({"candidate_step_id": 2, "confidence": 0.8})
        result = ErrorLocatorAgent._extract_json(raw)
        assert result["candidate_step_id"] == 2

    def test_markdown_json_block(self):
        raw = '```json\n{"candidate_step_id": 3, "confidence": 0.9}\n```'
        result = ErrorLocatorAgent._extract_json(raw)
        assert result["candidate_step_id"] == 3

    def test_markdown_no_lang(self):
        raw = '```\n{"candidate_step_id": 4}\n```'
        result = ErrorLocatorAgent._extract_json(raw)
        assert result["candidate_step_id"] == 4

    def test_json_embedded_in_prose(self):
        raw = 'Here is my analysis: {"candidate_step_id": 2, "confidence": 0.7} done.'
        result = ErrorLocatorAgent._extract_json(raw)
        assert result["candidate_step_id"] == 2

    def test_malformed_returns_empty(self):
        result = ErrorLocatorAgent._extract_json("No JSON here at all.")
        assert result == {}

    def test_empty_string(self):
        result = ErrorLocatorAgent._extract_json("")
        assert result == {}


# ---------------------------------------------------------------------------
# ErrorLocatorAgent — analyze (initial)
# ---------------------------------------------------------------------------


class TestErrorLocatorAgentInitial:
    @patch("mica.error_locator.error_locator.OpenAI")
    def test_analyze_returns_location_result(self, mock_openai_cls, locator_config, sample_meta, sample_steps):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_llm_response(
            _json_response(candidate_step_id=2, category="wrong_tool_call")
        )

        agent = ErrorLocatorAgent(locator_config)
        result = agent.analyze(sample_meta, sample_steps)

        assert isinstance(result, LocationResult)
        assert result.candidate_step_index == 2
        assert result.error_category == "wrong_tool_call"
        assert result.confidence == pytest.approx(0.85)
        assert result.candidate_step_id == sample_steps[1].step_id  # step_index=2

    @patch("mica.error_locator.error_locator.OpenAI")
    def test_analyze_clamps_out_of_range_index(self, mock_openai_cls, locator_config, sample_meta, sample_steps):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        # LLM returns step 99 which is out of range (only 5 steps)
        mock_client.chat.completions.create.return_value = _make_llm_response(
            _json_response(candidate_step_id=99)
        )

        agent = ErrorLocatorAgent(locator_config)
        result = agent.analyze(sample_meta, sample_steps)

        assert 1 <= result.candidate_step_index <= len(sample_steps)

    @patch("mica.error_locator.error_locator.OpenAI")
    def test_analyze_unknown_category_normalized(self, mock_openai_cls, locator_config, sample_meta, sample_steps):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_llm_response(
            json.dumps({
                "candidate_step_id": 1,
                "confidence": 0.5,
                "failure_hypothesis": "unknown",
                "error_category": "completely_invalid_category",
                "reasoning": "",
            })
        )

        agent = ErrorLocatorAgent(locator_config)
        result = agent.analyze(sample_meta, sample_steps)

        assert result.error_category == "other"

    @patch("mica.error_locator.error_locator.OpenAI")
    def test_analyze_malformed_json_uses_defaults(self, mock_openai_cls, locator_config, sample_meta, sample_steps):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_llm_response(
            "I cannot parse this as JSON."
        )

        agent = ErrorLocatorAgent(locator_config)
        result = agent.analyze(sample_meta, sample_steps)

        assert isinstance(result, LocationResult)
        assert result.candidate_step_index == 1  # default
        assert result.error_category == "other"

    def test_analyze_raises_on_empty_steps(self, locator_config, sample_meta):
        with patch("mica.error_locator.error_locator.OpenAI"):
            agent = ErrorLocatorAgent(locator_config)
            with pytest.raises(ValueError, match="no steps"):
                agent.analyze(sample_meta, steps=[])


# ---------------------------------------------------------------------------
# ErrorLocatorAgent — analyze (retry)
# ---------------------------------------------------------------------------


class TestErrorLocatorAgentRetry:
    @patch("mica.error_locator.error_locator.OpenAI")
    def test_retry_passes_previous_attempts(self, mock_openai_cls, locator_config, sample_meta, sample_steps):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_llm_response(
            _json_response(candidate_step_id=3, category="missing_context")
        )

        agent = ErrorLocatorAgent(locator_config)
        prev = [LocationResult(
            candidate_step_id=sample_steps[1].step_id,
            candidate_step_index=2,
            confidence=0.7,
            failure_hypothesis="tried step 2",
            error_category="wrong_tool_call",
            reasoning="",
        )]
        result = agent.analyze(sample_meta, sample_steps, previous_attempts=prev,
                               replay_result="Still failed after skipping step 2.")

        assert result.candidate_step_index == 3
        assert result.error_category == "missing_context"

        # Verify the system call included retry context
        call_args = mock_client.chat.completions.create.call_args
        user_content = call_args[1]["messages"][1]["content"]
        assert "step 2" in user_content.lower() or "Step 2" in user_content


# ---------------------------------------------------------------------------
# ERROR_CATEGORIES completeness
# ---------------------------------------------------------------------------


class TestErrorCategories:
    def test_all_expected_categories_present(self):
        expected = {
            "wrong_tool_call",
            "missing_context",
            "hallucination",
            "incomplete_plan",
            "wrong_file",
            "other",
        }
        assert set(ERROR_CATEGORIES) == expected

    def test_other_is_in_list(self):
        assert "other" in ERROR_CATEGORIES


# ---------------------------------------------------------------------------
# LocationLoop — success cases
# ---------------------------------------------------------------------------


class TestLocationLoopSuccess:
    def _make_loop_with_mocks(self, locator_config, replay_config, tmp_path):
        """Return a LocationLoop with mocked locator and replay engine."""
        loop = LocationLoop.__new__(LocationLoop)
        loop.log_dir = str(tmp_path / "logs")
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = None
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()
        return loop

    def test_success_on_first_round(self, locator_config, replay_config, tmp_path, failed_trajectory, sample_steps):
        loop = self._make_loop_with_mocks(locator_config, replay_config, tmp_path)

        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=sample_steps[1].step_id,
            candidate_step_index=2,
            confidence=0.9,
            failure_hypothesis="step 2 failed",
            error_category="wrong_tool_call",
            reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            original_trajectory_id="traj-test-001",
            intervention_step_id=sample_steps[1].step_id,
            intervention_type="skip",
            new_trajectory_path="/tmp/replay.jsonl",
            success=True,
            total_steps=4,
        )

        result = loop.run(failed_trajectory)

        assert not result.exhausted
        assert result.rounds_used == 1
        assert result.error_step_index == 2
        assert result.error_type == "wrong_tool_call"
        assert result.error_step_id == sample_steps[1].step_id

    def test_success_on_third_round(self, locator_config, replay_config, tmp_path, failed_trajectory, sample_steps):
        loop = self._make_loop_with_mocks(locator_config, replay_config, tmp_path)

        # Rounds 1 and 2 return wrong candidate (step 1, step 3); round 3 correct (step 2)
        side_effects_locate = [
            LocationResult(
                candidate_step_id=sample_steps[0].step_id, candidate_step_index=1,
                confidence=0.6, failure_hypothesis="step 1 failed",
                error_category="missing_context", reasoning="",
            ),
            LocationResult(
                candidate_step_id=sample_steps[2].step_id, candidate_step_index=3,
                confidence=0.7, failure_hypothesis="step 3 failed",
                error_category="hallucination", reasoning="",
            ),
            LocationResult(
                candidate_step_id=sample_steps[1].step_id, candidate_step_index=2,
                confidence=0.95, failure_hypothesis="step 2 is root cause",
                error_category="wrong_tool_call", reasoning="",
            ),
        ]
        loop.locator.analyze.side_effect = side_effects_locate

        loop._legacy_replay.replay_with_intervention.side_effect = [
            ReplayResult("traj-test-001", sample_steps[0].step_id, "skip", "/tmp/r1.jsonl", False, 5),
            ReplayResult("traj-test-001", sample_steps[2].step_id, "skip", "/tmp/r2.jsonl", False, 5),
            ReplayResult("traj-test-001", sample_steps[1].step_id, "skip", "/tmp/r3.jsonl", True, 4),
        ]

        result = loop.run(failed_trajectory)

        assert not result.exhausted
        assert result.rounds_used == 3
        assert result.error_step_index == 2
        assert result.error_type == "wrong_tool_call"
        assert len(result.attempts) == 3


# ---------------------------------------------------------------------------
# LocationLoop — exhaustion
# ---------------------------------------------------------------------------


class TestLocationLoopExhausted:
    def _make_loop(self, tmp_path):
        loop = LocationLoop.__new__(LocationLoop)
        loop.log_dir = str(tmp_path / "logs")
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = None
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()
        return loop

    def test_exhausted_after_10_rounds(self, tmp_path, failed_trajectory, sample_steps):
        loop = self._make_loop(tmp_path)

        # Locator always returns step 1
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=sample_steps[0].step_id, candidate_step_index=1,
            confidence=0.5, failure_hypothesis="step 1", error_category="other", reasoning="",
        )
        # Replay always fails
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-test-001", sample_steps[0].step_id, "skip", "/tmp/r.jsonl", False, 5
        )

        result = loop.run(failed_trajectory)

        assert result.exhausted
        assert result.rounds_used == LocationLoop.MAX_ROUNDS
        assert result.error_step_id is None
        assert result.error_type is None

    def test_duplicate_candidate_does_not_repeat_replay(self, tmp_path, failed_trajectory, sample_steps):
        """When the locator repeats the same step, replay should be skipped."""
        loop = self._make_loop(tmp_path)

        # Each round returns the same step
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=sample_steps[0].step_id, candidate_step_index=1,
            confidence=0.5, failure_hypothesis="step 1", error_category="other", reasoning="",
        )
        # First replay returns failure; subsequent calls should not happen
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-test-001", sample_steps[0].step_id, "skip", "/tmp/r.jsonl", False, 5
        )

        result = loop.run(failed_trajectory)

        assert result.exhausted
        # Replay was only called once (round 1); subsequent rounds were de-duped
        assert loop._legacy_replay.replay_with_intervention.call_count == 1


# ---------------------------------------------------------------------------
# LocationLoop — replay error handling
# ---------------------------------------------------------------------------


class TestLocationLoopReplayError:
    def test_replay_exception_continues_loop(self, tmp_path, failed_trajectory, sample_steps):
        loop = LocationLoop.__new__(LocationLoop)
        loop.log_dir = str(tmp_path / "logs")
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = None
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()

        # Cycle through steps so each round returns a distinct step_id
        loop.locator.analyze.side_effect = [
            LocationResult(
                candidate_step_id=sample_steps[i % len(sample_steps)].step_id,
                candidate_step_index=(i % len(sample_steps)) + 1,
                confidence=0.5,
                failure_hypothesis="x",
                error_category="other",
                reasoning="",
            )
            for i in range(LocationLoop.MAX_ROUNDS)
        ]
        # Replay always raises
        loop._legacy_replay.replay_with_intervention.side_effect = RuntimeError("Sandbox error")

        result = loop.run(failed_trajectory)

        assert result.exhausted  # ran out of rounds without success


# ---------------------------------------------------------------------------
# LocationLoop — log file creation
# ---------------------------------------------------------------------------


class TestLocationLoopLogs:
    def test_log_file_created(self, tmp_path, failed_trajectory, sample_steps):
        loop = LocationLoop.__new__(LocationLoop)
        log_dir = str(tmp_path / "logs" / "phase2_error_location")
        loop.log_dir = log_dir
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = None
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()

        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=sample_steps[1].step_id, candidate_step_index=2,
            confidence=0.9, failure_hypothesis="step 2",
            error_category="wrong_tool_call", reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-test-001", sample_steps[1].step_id, "skip", "/tmp/r.jsonl", True, 4
        )

        loop.run(failed_trajectory)

        log_path = Path(log_dir) / "traj-test-001.jsonl"
        assert log_path.exists()

        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        event_types = [e["event_type"] for e in entries]
        assert "loop_start" in event_types
        assert "loop_success" in event_types

    def test_exhausted_log_has_loop_exhausted_event(self, tmp_path, failed_trajectory, sample_steps):
        loop = LocationLoop.__new__(LocationLoop)
        log_dir = str(tmp_path / "logs" / "phase2_error_location")
        loop.log_dir = log_dir
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = None
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()

        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=sample_steps[0].step_id, candidate_step_index=1,
            confidence=0.5, failure_hypothesis="x", error_category="other", reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-test-001", sample_steps[0].step_id, "skip", "/tmp/r.jsonl", False, 5
        )

        loop.run(failed_trajectory)

        log_path = Path(log_dir) / "traj-test-001.jsonl"
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        event_types = [e["event_type"] for e in entries]
        assert "loop_exhausted" in event_types


# ---------------------------------------------------------------------------
# LocationLoop.save_results
# ---------------------------------------------------------------------------


class TestSaveResults:
    def test_save_excludes_exhausted(self, tmp_path):
        results = [
            LocationLoopResult(
                trajectory_id="t1", task_id="task-1",
                error_step_id="uuid-001", error_step_index=2,
                error_type="wrong_tool_call", exhausted=False, rounds_used=3,
            ),
            LocationLoopResult(
                trajectory_id="t2", task_id="task-2",
                error_step_id=None, error_step_index=None,
                error_type=None, exhausted=True, rounds_used=10,
            ),
        ]
        out = str(tmp_path / "labeled.jsonl")
        LocationLoop.save_results(results, out)

        lines = Path(out).read_text().splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["trajectory_id"] == "t1"
        assert data["error_type"] == "wrong_tool_call"

    def test_save_creates_parent_dirs(self, tmp_path):
        results = [
            LocationLoopResult(
                trajectory_id="t1", task_id="task-1",
                error_step_id="uuid-001", error_step_index=1,
                error_type="hallucination", exhausted=False, rounds_used=1,
            ),
        ]
        out = str(tmp_path / "deep" / "nested" / "labeled.jsonl")
        LocationLoop.save_results(results, out)
        assert Path(out).exists()

    def test_save_empty_results(self, tmp_path):
        out = str(tmp_path / "empty.jsonl")
        LocationLoop.save_results([], out)
        assert Path(out).read_text() == ""


# ---------------------------------------------------------------------------
# ErrorLocatorAgent._validate_location_result  (1.2.6)
# ---------------------------------------------------------------------------


class TestValidateLocationResult:
    """Tests for the AgentTracer-v2-inspired step validation logic."""

    def _make_result(self, step_id, step_index):
        return LocationResult(
            candidate_step_id=step_id,
            candidate_step_index=step_index,
            confidence=0.8,
            failure_hypothesis="test",
            error_category="other",
            reasoning="",
        )

    def test_valid_result_passes(self, sample_steps):
        step = sample_steps[1]  # step_index=2
        result = self._make_result(step.step_id, 2)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert is_valid
        assert reason == "ok"

    def test_empty_step_id_fails(self, sample_steps):
        result = self._make_result("", 1)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert not is_valid
        assert "empty" in reason

    def test_nonexistent_step_id_fails(self, sample_steps):
        result = self._make_result("00000000-0000-0000-0000-000000000000", 1)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert not is_valid
        assert "does not exist" in reason

    def test_out_of_range_index_fails(self, sample_steps):
        step = sample_steps[0]
        result = self._make_result(step.step_id, 999)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert not is_valid
        assert "out of valid range" in reason

    def test_zero_index_fails(self, sample_steps):
        step = sample_steps[0]
        result = self._make_result(step.step_id, 0)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert not is_valid
        assert "out of valid range" in reason

    def test_inconsistent_id_and_index_fails(self, sample_steps):
        # step_index=1 belongs to sample_steps[0], but we give step_id of sample_steps[2]
        wrong_id = sample_steps[2].step_id
        result = self._make_result(wrong_id, 1)
        is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
        assert not is_valid
        assert "maps to" in reason

    def test_all_steps_valid(self, sample_steps):
        for step in sample_steps:
            result = self._make_result(step.step_id, step.step_index)
            is_valid, reason = ErrorLocatorAgent._validate_location_result(result, sample_steps)
            assert is_valid, f"Step {step.step_index} should be valid: {reason}"


# ---------------------------------------------------------------------------
# ErrorLocatorAgent._build_retry_prompt — excluded_steps injected  (1.2.6)
# ---------------------------------------------------------------------------


class TestRetryPromptExcludedSteps:
    """Verify that the retry prompt contains the hard exclusion constraint."""

    @patch("mica.error_locator.error_locator.OpenAI")
    def test_excluded_steps_in_retry_prompt(
        self, mock_openai_cls, locator_config, sample_meta, sample_steps
    ):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _make_llm_response(
            _json_response(candidate_step_id=3, category="hallucination")
        )

        agent = ErrorLocatorAgent(locator_config)
        prev_attempts = [
            LocationResult(
                candidate_step_id=sample_steps[0].step_id,
                candidate_step_index=1,
                confidence=0.7,
                failure_hypothesis="tried step 1",
                error_category="wrong_tool_call",
                reasoning="",
            ),
            LocationResult(
                candidate_step_id=sample_steps[1].step_id,
                candidate_step_index=2,
                confidence=0.6,
                failure_hypothesis="tried step 2",
                error_category="missing_context",
                reasoning="",
            ),
        ]

        agent.analyze(
            sample_meta,
            sample_steps,
            previous_attempts=prev_attempts,
            replay_result="Still failed.",
        )

        call_args = mock_client.chat.completions.create.call_args
        user_content = call_args[1]["messages"][1]["content"]

        # The retry prompt must name the excluded steps explicitly
        assert "1, 2" in user_content or "1,2" in user_content
        # The critical constraint block must be present
        assert "FORBIDDEN" in user_content or "CRITICAL CONSTRAINT" in user_content
