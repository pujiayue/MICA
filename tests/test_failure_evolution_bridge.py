"""
Tests for failure_evolution_bridge:
  - location_result_to_failure_case()
  - FailureDrivenEvolutionPipeline (unit + integration)

No GPU, no real LLM, no OpenHands SDK required.
"""

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep, TrajectoryRecorder
from mica.error_locator.failure_evolution_bridge import (
    FailureDrivenEvolutionPipeline,
    location_result_to_failure_case,
)
from mica.error_locator.location_loop import LocationLoopResult
from mica.skills import (
    CodingSkill,
    MockEmbeddingService,
    MockLLMClient,
    SkillLibrary,
    SkillMetadata,
)
from mica.skills.failure_bridge import FailureCase


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_meta(trajectory_id: str = "traj-1", task_id: str = "task-1") -> TrajectoryMeta:
    return TrajectoryMeta(
        trajectory_id=trajectory_id,
        task_id=task_id,
        task_description="Fix the ImportError in the foo module.",
        benchmark="swebench_lite",
        started_at="2026-05-01T00:00:00+00:00",
    )


def _make_steps(n: int = 4) -> list[TrajectoryStep]:
    steps = []
    for i in range(n):
        steps.append(
            TrajectoryStep(
                step_id=str(uuid.uuid4()),
                step_index=i + 1,
                timestamp="2026-05-01T00:00:00+00:00",
                action_type="bash",
                action_content=f"run command at step {i + 1}",
                observation=f"output of step {i + 1}",
            )
        )
    return steps


def _make_location_result(
    error_step_index: int = 2,
    error_type: str = "wrong_tool_call",
    exhausted: bool = False,
) -> LocationLoopResult:
    return LocationLoopResult(
        trajectory_id="traj-1",
        task_id="task-1",
        error_step_id=str(uuid.uuid4()),
        error_step_index=error_step_index,
        error_type=error_type,
        exhausted=exhausted,
        rounds_used=1,
    )


def _write_fake_trajectory(tmp_path: Path) -> str:
    """Write a minimal failed-trajectory JSONL that TrajectoryRecorder.load() can read."""
    traj_id = "traj-bridge-test"
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{traj_id}.jsonl"

    meta = TrajectoryMeta(
        trajectory_id=traj_id,
        task_id="task-bridge-001",
        task_description="Fix the failing test in conftest.py",
        benchmark="swebench_lite",
        started_at="2026-05-01T00:00:00+00:00",
        success=False,
        total_steps=3,
    )
    import dataclasses
    lines = [json.dumps({"record_type": "meta", **dataclasses.asdict(meta)})]
    for i in range(3):
        step = TrajectoryStep(
            step_id=str(uuid.uuid4()),
            step_index=i + 1,
            timestamp="2026-05-01T00:00:00+00:00",
            action_type="bash",
            action_content=f"step {i + 1} action",
            observation=f"step {i + 1} output",
        )
        lines.append(json.dumps({"record_type": "step", **dataclasses.asdict(step)}))
    lines.append(json.dumps({"record_type": "finish", "success": False, "final_patch": ""}))
    path.write_text("\n".join(lines))
    return str(path)


def _base_configs() -> tuple[dict, dict]:
    cfg = {
        "model": "openai/test-model",
        "api_key": "token-test",
        "base_url": "http://localhost:9999/v1",
    }
    return cfg, cfg


def _make_pipeline(tmp_path: Path) -> FailureDrivenEvolutionPipeline:
    locator_cfg, replay_cfg = _base_configs()
    return FailureDrivenEvolutionPipeline(
        locator_config=locator_cfg,
        replay_config=replay_cfg,
        llm=MockLLMClient(),
        embed_service=MockEmbeddingService(),
        loop_kwargs={"skip_replay": True, "log_dir": str(tmp_path / "logs")},
    )


def _make_skill(name: str = "fix_import_error") -> CodingSkill:
    return CodingSkill(
        name=name,
        document="Fix Python ImportError by checking sys.path.",
        content="1. Run grep. 2. Check __init__.py.",
        actions=["bash", "file_read"],
        metadata=SkillMetadata(skill_type="functional"),
    )


# ---------------------------------------------------------------------------
# location_result_to_failure_case
# ---------------------------------------------------------------------------

class TestLocationResultToFailureCase:

    def test_basic_conversion(self):
        steps = _make_steps(4)
        result = _make_location_result(error_step_index=2)
        meta = _make_meta()

        case = location_result_to_failure_case(result, meta, steps, epoch=3)

        assert case.trajectory_id == result.trajectory_id
        assert case.task_id == result.task_id
        assert case.task_description == meta.task_description
        assert case.error_step_id == result.error_step_id
        assert case.error_type == result.error_type
        assert case.epoch == 3

    def test_failed_action_extracted_from_correct_step(self):
        steps = _make_steps(4)
        result = _make_location_result(error_step_index=3)
        meta = _make_meta()

        case = location_result_to_failure_case(result, meta, steps, epoch=0)

        # step_index 3 → 0-based 2
        assert case.failed_action == steps[2].action_content[:300]

    def test_none_step_index_gives_no_failed_action(self):
        steps = _make_steps(4)
        result = LocationLoopResult(
            trajectory_id="t1", task_id="k1",
            error_step_id=None, error_step_index=None,
            error_type=None, exhausted=False, rounds_used=1,
        )
        meta = _make_meta()

        case = location_result_to_failure_case(result, meta, steps)
        assert case.failed_action is None

    def test_out_of_range_step_index_gives_no_failed_action(self):
        steps = _make_steps(2)
        result = _make_location_result(error_step_index=99)
        meta = _make_meta()

        case = location_result_to_failure_case(result, meta, steps)
        assert case.failed_action is None

    def test_task_description_truncated_to_500(self):
        meta = _make_meta()
        meta.task_description = "x" * 800
        result = _make_location_result()

        case = location_result_to_failure_case(result, meta, _make_steps())
        assert len(case.task_description) == 500

    def test_failed_action_truncated_to_300(self):
        steps = _make_steps(1)
        steps[0].action_content = "a" * 500
        result = _make_location_result(error_step_index=1)

        case = location_result_to_failure_case(result, _make_meta(), steps)
        assert len(case.failed_action) == 300

    def test_default_epoch_is_zero(self):
        case = location_result_to_failure_case(
            _make_location_result(), _make_meta(), _make_steps()
        )
        assert case.epoch == 0


# ---------------------------------------------------------------------------
# LocationLoop callback integration
# ---------------------------------------------------------------------------

class TestLocationLoopCallback:
    """Verify that LocationLoop fires on_located at the right moments."""

    def _make_loop(self, tmp_path, on_located=None):
        from mica.error_locator.location_loop import LocationLoop
        loop = LocationLoop.__new__(LocationLoop)
        loop.log_dir = str(tmp_path / "logs")
        loop.replay_output_dir = str(tmp_path / "replays")
        loop.use_step_level_replay = False
        loop.skip_replay = False
        loop._on_located = on_located
        loop._step_replay = None
        loop._legacy_replay = MagicMock()
        loop.locator = MagicMock()
        return loop

    def test_callback_fired_on_success(self, tmp_path):
        from mica.act_agent.trajectory_recorder import TrajectoryRecorder
        import dataclasses

        # Write a minimal trajectory
        traj_path = _write_fake_trajectory(tmp_path)
        meta, steps = TrajectoryRecorder.load(traj_path)

        called_with: list[tuple] = []

        def cb(result, m, s):
            called_with.append((result, m, s))

        from mica.error_locator.error_locator import LocationResult
        from mica.act_agent.replay_engine import ReplayResult

        loop = self._make_loop(tmp_path, on_located=cb)
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=steps[0].step_id,
            candidate_step_index=1,
            confidence=0.9,
            failure_hypothesis="step 1 is wrong",
            error_category="wrong_tool_call",
            reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            original_trajectory_id=meta.trajectory_id,
            intervention_step_id=steps[0].step_id,
            intervention_type="skip",
            new_trajectory_path="/tmp/r.jsonl",
            success=True,
            total_steps=2,
        )

        result = loop.run(traj_path)

        assert not result.exhausted
        assert len(called_with) == 1
        cb_result, cb_meta, cb_steps = called_with[0]
        assert cb_result.trajectory_id == meta.trajectory_id
        assert cb_meta.task_id == meta.task_id
        assert len(cb_steps) == len(steps)

    def test_callback_not_fired_when_exhausted(self, tmp_path):
        from mica.error_locator.error_locator import LocationResult
        from mica.act_agent.replay_engine import ReplayResult

        traj_path = _write_fake_trajectory(tmp_path)

        called = []
        loop = self._make_loop(tmp_path, on_located=lambda r, m, s: called.append(r))
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=str(uuid.uuid4()),
            candidate_step_index=1,
            confidence=0.5,
            failure_hypothesis="x",
            error_category="other",
            reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-1", str(uuid.uuid4()), "skip", "/tmp/r.jsonl", False, 3
        )

        result = loop.run(traj_path)
        assert result.exhausted
        assert called == []

    def test_callback_exception_does_not_crash_loop(self, tmp_path):
        from mica.error_locator.error_locator import LocationResult
        from mica.act_agent.replay_engine import ReplayResult

        traj_path = _write_fake_trajectory(tmp_path)
        _, steps = TrajectoryRecorder.load(traj_path)

        def bad_cb(r, m, s):
            raise RuntimeError("callback exploded")

        loop = self._make_loop(tmp_path, on_located=bad_cb)
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=steps[0].step_id,
            candidate_step_index=1,
            confidence=0.9,
            failure_hypothesis="x",
            error_category="wrong_tool_call",
            reasoning="",
        )
        loop._legacy_replay.replay_with_intervention.return_value = ReplayResult(
            "traj-1", steps[0].step_id, "skip", "/tmp/r.jsonl", True, 2
        )

        result = loop.run(traj_path)
        # Loop must succeed even if callback raises
        assert not result.exhausted

    def test_callback_fired_via_skip_replay_path(self, tmp_path):
        from mica.error_locator.error_locator import LocationResult

        traj_path = _write_fake_trajectory(tmp_path)
        _, steps = TrajectoryRecorder.load(traj_path)

        called_with: list = []

        loop = self._make_loop(tmp_path, on_located=lambda r, m, s: called_with.append(r))
        loop.skip_replay = True  # fast path
        loop.locator.analyze.return_value = LocationResult(
            candidate_step_id=steps[1].step_id,
            candidate_step_index=2,
            confidence=0.85,
            failure_hypothesis="step 2 failed",
            error_category="missing_context",
            reasoning="",
        )

        result = loop.run(traj_path)

        assert not result.exhausted
        assert len(called_with) == 1
        assert called_with[0].error_step_index == 2


# ---------------------------------------------------------------------------
# FailureDrivenEvolutionPipeline._process_trajectory
# ---------------------------------------------------------------------------

class TestProcessTrajectory:

    def test_located_trajectory_adds_to_collector(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        traj_path = _write_fake_trajectory(tmp_path)

        from mica.error_locator.error_locator import LocationResult

        with patch(
            "mica.error_locator.failure_evolution_bridge.LocationLoop"
        ) as MockLoop:
            instance = MagicMock()
            MockLoop.return_value = instance

            captured = {}

            def fake_init(locator_config, replay_config, on_located=None, **kw):
                captured["cb"] = on_located
                return instance

            MockLoop.side_effect = fake_init

            _, steps = TrajectoryRecorder.load(traj_path)
            meta, _ = TrajectoryRecorder.load(traj_path)

            def fake_run(path):
                if captured.get("cb"):
                    r = _make_location_result(error_step_index=1)
                    captured["cb"](r, meta, steps)
                return _make_location_result()

            instance.run.side_effect = fake_run

            found = pipeline._process_trajectory(traj_path, epoch=0)

        assert found is True
        assert len(pipeline.collector) == 1

    def test_exhausted_trajectory_not_added_to_collector(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        traj_path = _write_fake_trajectory(tmp_path)

        with patch(
            "mica.error_locator.failure_evolution_bridge.LocationLoop"
        ) as MockLoop:
            instance = MagicMock()
            MockLoop.side_effect = lambda *a, **kw: instance
            # callback never called (exhausted)
            instance.run.return_value = _make_location_result(exhausted=True)

            found = pipeline._process_trajectory(traj_path, epoch=0)

        assert found is False
        assert len(pipeline.collector) == 0

    def test_failure_case_has_correct_epoch(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        traj_path = _write_fake_trajectory(tmp_path)

        meta, steps = TrajectoryRecorder.load(traj_path)
        captured = {}

        with patch(
            "mica.error_locator.failure_evolution_bridge.LocationLoop"
        ) as MockLoop:
            instance = MagicMock()

            def fake_init(locator_config, replay_config, on_located=None, **kw):
                captured["cb"] = on_located
                return instance

            MockLoop.side_effect = fake_init

            def fake_run(path):
                if captured.get("cb"):
                    captured["cb"](_make_location_result(), meta, steps)

            instance.run.side_effect = fake_run

            pipeline._process_trajectory(traj_path, epoch=7)

        cases = pipeline.collector.get_all()
        assert len(cases) == 1
        assert cases[0].epoch == 7


# ---------------------------------------------------------------------------
# FailureDrivenEvolutionPipeline.run
# ---------------------------------------------------------------------------

class TestFailureDrivenEvolutionPipelineRun:

    def test_run_returns_library(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        traj_path = _write_fake_trajectory(tmp_path)
        library = SkillLibrary()
        library.add(_make_skill())

        with patch(
            "mica.error_locator.failure_evolution_bridge.LocationLoop"
        ) as MockLoop:
            instance = MagicMock()
            MockLoop.side_effect = lambda *a, **kw: instance
            instance.run.return_value = _make_location_result(exhausted=True)

            result = pipeline.run([traj_path], library=library, epoch=0)

        assert isinstance(result, SkillLibrary)

    def test_run_processes_all_trajectories(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        paths = [_write_fake_trajectory(tmp_path / f"t{i}") for i in range(3)]

        call_count = [0]

        with patch.object(pipeline, "_process_trajectory", return_value=False) as mock_proc:
            pipeline.run(paths, library=SkillLibrary(), epoch=0)

        assert mock_proc.call_count == 3

    def test_run_exception_in_one_trajectory_continues(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        paths = [_write_fake_trajectory(tmp_path / f"t{i}") for i in range(3)]

        call_results = [RuntimeError("boom"), False, False]

        def proc_side_effect(path, epoch):
            val = call_results.pop(0)
            if isinstance(val, Exception):
                raise val
            return val

        with patch.object(pipeline, "_process_trajectory", side_effect=proc_side_effect):
            result = pipeline.run(paths, library=SkillLibrary(), epoch=0)

        assert isinstance(result, SkillLibrary)

    def test_run_calls_evolver_with_collector(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        traj_path = _write_fake_trajectory(tmp_path)
        library = SkillLibrary()
        library.add(_make_skill())

        with patch.object(pipeline.evolver, "evolve", return_value=library) as mock_evolve:
            with patch.object(pipeline, "_process_trajectory", return_value=True):
                pipeline.run([traj_path], library=library, epoch=2, reward=0.4)

        mock_evolve.assert_called_once_with(library, pipeline.collector, reward=0.4)

    def test_run_passes_epoch_to_process_trajectory(self, tmp_path):
        pipeline = _make_pipeline(tmp_path)
        paths = [_write_fake_trajectory(tmp_path / f"t{i}") for i in range(2)]

        with patch.object(pipeline, "_process_trajectory", return_value=False) as mock_proc:
            pipeline.run(paths, library=SkillLibrary(), epoch=5)

        for call in mock_proc.call_args_list:
            _, kwargs = call
            assert kwargs.get("epoch", call[0][1]) == 5


# ---------------------------------------------------------------------------
# FailureDrivenEvolutionPipeline.create (factory)
# ---------------------------------------------------------------------------

class TestPipelineFactory:

    def test_create_mock_returns_pipeline(self):
        locator_cfg, replay_cfg = _base_configs()
        pipeline = FailureDrivenEvolutionPipeline.create(
            locator_config=locator_cfg,
            replay_config=replay_cfg,
            mock=True,
        )
        assert isinstance(pipeline, FailureDrivenEvolutionPipeline)
        assert pipeline.collector is not None
        assert pipeline.evolver is not None

    def test_create_mock_with_loop_kwargs(self):
        locator_cfg, replay_cfg = _base_configs()
        pipeline = FailureDrivenEvolutionPipeline.create(
            locator_config=locator_cfg,
            replay_config=replay_cfg,
            mock=True,
            loop_kwargs={"skip_replay": True},
        )
        assert pipeline.loop_kwargs["skip_replay"] is True


# ---------------------------------------------------------------------------
# End-to-end: full bridge with skip_replay (no real LLM)
# ---------------------------------------------------------------------------

class TestFailureBridgeEndToEnd:

    def test_full_bridge_with_skip_replay(self, tmp_path):
        """
        Use skip_replay=True so LocationLoop skips the replay engine entirely.
        Verifies collector is populated and evolve() is called.
        Patches ErrorLocatorAgent at the class level to avoid real HTTP client init.
        """
        from mica.error_locator.error_locator import LocationResult

        locator_cfg, replay_cfg = _base_configs()
        pipeline = FailureDrivenEvolutionPipeline(
            locator_config=locator_cfg,
            replay_config=replay_cfg,
            llm=MockLLMClient(),
            embed_service=MockEmbeddingService(),
            loop_kwargs={
                "skip_replay": True,
                "log_dir": str(tmp_path / "logs"),
            },
        )

        traj_path = _write_fake_trajectory(tmp_path)
        _, steps = TrajectoryRecorder.load(traj_path)

        library = SkillLibrary()
        library.add(_make_skill())

        mock_locator = MagicMock()
        mock_locator.analyze.return_value = LocationResult(
            candidate_step_id=steps[0].step_id,
            candidate_step_index=1,
            confidence=0.9,
            failure_hypothesis="step 1 is the culprit",
            error_category="wrong_tool_call",
            reasoning="",
        )

        with patch(
            "mica.error_locator.location_loop.ErrorLocatorAgent",
            return_value=mock_locator,
        ):
            evolved = pipeline.run([traj_path], library=library, epoch=1, reward=0.5)

        assert isinstance(evolved, SkillLibrary)
        cases = pipeline.collector.get_all()
        assert len(cases) == 1
        assert cases[0].error_type == "wrong_tool_call"
        assert cases[0].epoch == 1
        assert cases[0].failed_action is not None
