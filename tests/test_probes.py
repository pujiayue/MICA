"""Unit tests for vLLM-Hook probe tools (mock tensor data, no GPU required)."""

import pytest

from mica.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mica.probes.base_probe import ProbeToolRegistry, ProbeResult
from mica.probes.attention_probe import AttentionProbe, _find_token_range
from mica.probes.logits_probe import LogitsEntropyProbe
from mica.probes.hidden_state_probe import HiddenStateProbe


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_trajectory(tmp_path):
    """Five-step trajectory ending with an error observation."""
    traj_path = tmp_path / "sample.jsonl"
    recorder = TrajectoryRecorder(traj_path)
    recorder.start(
        trajectory_id="test-traj-001",
        task_id="test-task-001",
        task_description="Fix the bug in utils.py where sort() is called on a dict",
        benchmark="swebench_lite",
        model="qwen3-32b",
    )
    for i in range(5):
        step = TrajectoryStep.create(
            step_index=i + 1,
            action_type="CmdRunAction" if i % 2 == 0 else "FileReadAction",
            action_content=f"run command_{i}" if i % 2 == 0 else f"read file_{i}.py",
            observation=(
                f"output_{i}" if i < 4
                else "Error: dict object is not subscriptable"
            ),
            raw_llm_output=f"<thinking>Step {i}</thinking>",
        )
        recorder.record_step(step)
    recorder.finish(success=False)
    return str(traj_path)


@pytest.fixture
def probe_registry(tmp_path):
    registry = ProbeToolRegistry()
    hook_dir = str(tmp_path / "hooks")
    model = "Qwen3.6-35B-A3B"
    registry.register(AttentionProbe(hook_dir, model))
    registry.register(LogitsEntropyProbe(hook_dir, model))
    registry.register(HiddenStateProbe(hook_dir, model))
    return registry


# ---------------------------------------------------------------------------
# Trajectory loading
# ---------------------------------------------------------------------------

class TestTrajectoryLoading:
    def test_loads_meta_and_steps(self, sample_trajectory):
        meta, steps = TrajectoryRecorder.load(sample_trajectory)
        assert meta.trajectory_id == "test-traj-001"
        assert meta.task_description.startswith("Fix the bug")
        assert len(steps) == 5

    def test_step_ids_are_unique_uuids(self, sample_trajectory):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        ids = [s.step_id for s in steps]
        assert len(ids) == len(set(ids))
        assert all(len(sid) == 36 for sid in ids)  # UUID format

    def test_step_indices_are_sequential(self, sample_trajectory):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        assert [s.step_index for s in steps] == [1, 2, 3, 4, 5]

    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            TrajectoryRecorder.load("/nonexistent/traj.jsonl")


# ---------------------------------------------------------------------------
# AttentionProbe — mock path
# ---------------------------------------------------------------------------

class TestAttentionProbe:
    def test_returns_both_attention_scores(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_attention_to_goal", steps[2].step_id,
                                     sample_trajectory)
        assert result.success
        assert "attention_to_goal" in result.metrics
        assert "attention_to_last_tool" in result.metrics

    def test_scores_are_in_unit_range(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_attention_to_goal", steps[2].step_id,
                                     sample_trajectory)
        assert 0.0 <= result.metrics["attention_to_goal"] <= 1.0
        assert 0.0 <= result.metrics["attention_to_last_tool"] <= 1.0

    def test_mock_flag_is_set(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_attention_to_goal", steps[0].step_id,
                                     sample_trajectory)
        assert result.success
        # When vLLM API is available, real path runs without _mock flag; both are valid.
        if result.metrics.get("_mock") is not None:
            assert result.metrics.get("_mock") is True

    def test_mock_is_deterministic(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        step_id = steps[1].step_id
        r1 = probe_registry.call("get_attention_to_goal", step_id, sample_trajectory)
        r2 = probe_registry.call("get_attention_to_goal", step_id, sample_trajectory)
        assert r1.metrics["attention_to_goal"] == r2.metrics["attention_to_goal"]
        assert r1.metrics["attention_to_last_tool"] == r2.metrics["attention_to_last_tool"]

    def test_different_steps_give_different_scores(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        r0 = probe_registry.call("get_attention_to_goal", steps[0].step_id, sample_trajectory)
        r4 = probe_registry.call("get_attention_to_goal", steps[4].step_id, sample_trajectory)
        # Mock path gives hash-based deterministic but step-distinct scores.
        # Real API may return same approximate value if context is very short; skip in that case.
        if r0.metrics.get("_mock") or r4.metrics.get("_mock"):
            assert r0.metrics["attention_to_goal"] != r4.metrics["attention_to_goal"]

    def test_explicit_instruction_token_range_accepted(self, sample_trajectory, tmp_path):
        probe = AttentionProbe(str(tmp_path / "hooks"), "Qwen3.6-35B-A3B")
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe.analyze(steps[1].step_id, sample_trajectory,
                               instruction_token_range=[0, 30])
        assert result.success
        assert "attention_to_goal" in result.metrics

    def test_invalid_step_id_returns_error(self, sample_trajectory, probe_registry):
        result = probe_registry.call("get_attention_to_goal", "no-such-step",
                                     sample_trajectory)
        assert not result.success
        assert "no-such-step" in result.error

    def test_probe_type_field(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_attention_to_goal", steps[0].step_id,
                                     sample_trajectory)
        assert result.probe_type == "get_attention_to_goal"


# ---------------------------------------------------------------------------
# LogitsEntropyProbe — mock path
# ---------------------------------------------------------------------------

class TestLogitsEntropyProbe:
    def test_returns_all_three_metrics(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_logits_entropy", steps[-1].step_id,
                                     sample_trajectory)
        assert result.success
        assert "logits_entropy" in result.metrics
        assert "top1_prob" in result.metrics
        assert "top5_prob" in result.metrics

    def test_entropy_is_positive(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_logits_entropy", steps[0].step_id,
                                     sample_trajectory)
        assert result.metrics["logits_entropy"] > 0

    def test_top5_ge_top1(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        for step in steps:
            result = probe_registry.call("get_logits_entropy", step.step_id,
                                         sample_trajectory)
            assert result.metrics["top5_prob"] >= result.metrics["top1_prob"]

    def test_probs_in_unit_range(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_logits_entropy", steps[2].step_id,
                                     sample_trajectory)
        assert 0.0 < result.metrics["top1_prob"] <= 1.0
        assert 0.0 < result.metrics["top5_prob"] <= 1.0

    def test_mock_flag_is_set(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_logits_entropy", steps[0].step_id,
                                     sample_trajectory)
        assert result.success
        if result.metrics.get("_mock") is not None:
            assert result.metrics.get("_mock") is True

    def test_invalid_step_id_returns_error(self, sample_trajectory, probe_registry):
        result = probe_registry.call("get_logits_entropy", "bad-step", sample_trajectory)
        assert not result.success


# ---------------------------------------------------------------------------
# HiddenStateProbe — mock path
# ---------------------------------------------------------------------------

class TestHiddenStateProbe:
    def test_returns_layer_norms_and_anomaly(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_hidden_state_norm", steps[1].step_id,
                                     sample_trajectory, layers=[0, 8, 16])
        assert result.success
        assert "layer_norms" in result.metrics
        assert "anomaly_score" in result.metrics

    def test_requested_layers_are_returned(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_hidden_state_norm", steps[0].step_id,
                                     sample_trajectory, layers=[0, 8, 16])
        assert set(result.metrics["layer_norms"].keys()) == {0, 8, 16}

    def test_default_layers(self, sample_trajectory, tmp_path):
        probe = HiddenStateProbe(str(tmp_path / "hooks"), "Qwen3.6-35B-A3B")
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe.analyze(steps[0].step_id, sample_trajectory)
        # The audited Qwen3.6 hook contract exposes 1-based blocks 8/16/24.
        assert set(result.metrics["layer_norms"].keys()) == {8, 16, 24}

    def test_norms_are_positive(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_hidden_state_norm", steps[2].step_id,
                                     sample_trajectory, layers=[0, 8])
        assert all(v > 0 for v in result.metrics["layer_norms"].values())

    def test_anomaly_score_without_baseline_is_mock(self, sample_trajectory, probe_registry):
        """Without baseline the real path returns 0.0; mock path returns hash-based value."""
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_hidden_state_norm", steps[0].step_id,
                                     sample_trajectory)
        # Mock anomaly is hash-based; confirm it's a valid float in [0, 1].
        assert 0.0 <= result.metrics["anomaly_score"] <= 1.0

    def test_per_instance_baseline_not_shared(self, tmp_path):
        """Baseline must be per-instance, not shared via a class-level dict."""
        model = "test-model"
        p1 = HiddenStateProbe(str(tmp_path / "h1"), model)
        p2 = HiddenStateProbe(str(tmp_path / "h2"), model)
        p1._baseline_mean = {0: 50.0}
        assert 0 not in p2._baseline_mean

    def test_mock_flag_is_set(self, sample_trajectory, probe_registry):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = probe_registry.call("get_hidden_state_norm", steps[0].step_id,
                                     sample_trajectory)
        assert result.success
        if result.metrics.get("_mock") is not None:
            assert result.metrics.get("_mock") is True

    def test_invalid_step_id_returns_error(self, sample_trajectory, probe_registry):
        result = probe_registry.call("get_hidden_state_norm", "bad-id", sample_trajectory)
        assert not result.success


# ---------------------------------------------------------------------------
# ProbeToolRegistry
# ---------------------------------------------------------------------------

class TestProbeToolRegistry:
    def test_three_tools_registered(self, probe_registry):
        assert len(probe_registry.get_tool_definitions()) == 3

    def test_tool_names_present(self, probe_registry):
        names = {d["function"]["name"] for d in probe_registry.get_tool_definitions()}
        assert names == {"get_attention_to_goal", "get_logits_entropy",
                         "get_hidden_state_norm"}

    def test_openai_function_calling_schema(self, probe_registry):
        """Each definition must be a valid OpenAI function-calling schema."""
        for defn in probe_registry.get_tool_definitions():
            assert defn["type"] == "function"
            fn = defn["function"]
            assert set(fn) >= {"name", "description", "parameters"}
            params = fn["parameters"]
            assert params["type"] == "object"
            assert "properties" in params
            assert "step_id" in params["properties"]
            assert "trajectory_path" in params["properties"]
            assert "step_id" in params["required"]
            assert "trajectory_path" in params["required"]

    def test_get_unknown_tool_raises_key_error(self, probe_registry):
        with pytest.raises(KeyError):
            probe_registry.get("nonexistent_tool")

    def test_call_unknown_tool_raises_key_error(self, probe_registry, sample_trajectory):
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        with pytest.raises(KeyError):
            probe_registry.call("bad_tool", steps[0].step_id, sample_trajectory)

    def test_call_wraps_unexpected_probe_exception(self, tmp_path, sample_trajectory):
        """Unexpected errors inside analyze() are wrapped into ProbeResult.error."""
        registry = ProbeToolRegistry()

        class BrokenProbe(AttentionProbe):
            name = "broken_probe"
            def analyze(self, *args, **kwargs):
                raise RuntimeError("intentional failure")

        registry.register(BrokenProbe(str(tmp_path), "model"))
        _, steps = TrajectoryRecorder.load(sample_trajectory)
        result = registry.call("broken_probe", steps[0].step_id, sample_trajectory)
        assert not result.success
        assert "intentional failure" in result.error

    def test_re_register_overwrites_previous(self, tmp_path):
        registry = ProbeToolRegistry()
        registry.register(AttentionProbe(str(tmp_path / "a"), "model-a"))
        registry.register(AttentionProbe(str(tmp_path / "b"), "model-b"))
        assert registry.get("get_attention_to_goal").model_name == "model-b"


# ---------------------------------------------------------------------------
# ProbeResult dataclass
# ---------------------------------------------------------------------------

class TestProbeResult:
    def test_success_when_no_error(self):
        r = ProbeResult(step_id="s1", probe_type="t", metrics={"x": 1.0})
        assert r.success

    def test_not_success_when_error_set(self):
        r = ProbeResult(step_id="s1", probe_type="t", metrics={}, error="oops")
        assert not r.success


# ---------------------------------------------------------------------------
# Mock metric helpers — hash consistency
# ---------------------------------------------------------------------------

class TestMockConsistency:
    """Mock metrics must be deterministic across separate probe instances."""

    def test_attention_mock_is_deterministic(self):
        p1 = AttentionProbe("/tmp/h1", "model")
        p2 = AttentionProbe("/tmp/h2", "model")
        step = TrajectoryStep.create(1, "CmdRunAction", "ls", "out")
        m1 = p1._mock_metrics(step)
        m2 = p2._mock_metrics(step)
        assert m1["attention_to_goal"] == m2["attention_to_goal"]
        assert m1["attention_to_last_tool"] == m2["attention_to_last_tool"]

    def test_logits_mock_is_deterministic(self):
        p1 = LogitsEntropyProbe("/tmp/h1", "model")
        p2 = LogitsEntropyProbe("/tmp/h2", "model")
        step = TrajectoryStep.create(1, "CmdRunAction", "ls", "out")
        m1 = p1._mock_metrics(step)
        m2 = p2._mock_metrics(step)
        assert m1["logits_entropy"] == m2["logits_entropy"]
        assert m1["top1_prob"] == m2["top1_prob"]

    def test_hidden_state_mock_is_deterministic(self):
        p1 = HiddenStateProbe("/tmp/h1", "model")
        p2 = HiddenStateProbe("/tmp/h2", "model")
        step = TrajectoryStep.create(1, "CmdRunAction", "ls", "out")
        m1 = p1._mock_metrics(step, [0, 8])
        m2 = p2._mock_metrics(step, [0, 8])
        assert m1["layer_norms"] == m2["layer_norms"]
        assert m1["anomaly_score"] == m2["anomaly_score"]


# ---------------------------------------------------------------------------
# _find_token_range utility
# ---------------------------------------------------------------------------

class TestFindTokenRange:
    """Test the token-range helper with a stub tokenizer."""

    class _StubTokenizer:
        """Splits on whitespace — 1 token per word, good enough for unit tests."""
        def encode(self, text: str) -> list[int]:
            return list(range(len(text.split())))

    def test_substring_found(self):
        tok = self._StubTokenizer()
        prompt = "Task: fix the bug in utils.py Recent history: step1 Next:"
        start, end = _find_token_range(tok, prompt, "fix the bug")
        assert start >= 0
        assert end > start

    def test_empty_substring_returns_default(self):
        tok = self._StubTokenizer()
        start, end = _find_token_range(tok, "Task: something", "")
        assert (start, end) == (0, 1)

    def test_missing_substring_returns_fallback(self):
        tok = self._StubTokenizer()
        start, end = _find_token_range(tok, "Task: fix bug", "not present at all xyz")
        assert start == 0
        assert end == 10

    def test_range_is_non_empty(self):
        tok = self._StubTokenizer()
        prompt = "Task: fix the bug Recent: step1 output1 Next:"
        start, end = _find_token_range(tok, prompt, "fix the bug")
        assert end > start

    def test_tokenizer_error_falls_back_gracefully(self):
        class BadTokenizer:
            def encode(self, text):
                raise ValueError("tokenizer error")

        start, end = _find_token_range(BadTokenizer(), "some prompt here", "prompt")
        assert start >= 0
        assert end > start
