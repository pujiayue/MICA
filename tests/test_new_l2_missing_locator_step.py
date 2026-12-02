from pathlib import Path
from types import SimpleNamespace

from mica.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mica.evaluation.new_l2_live_runtime import NewL2LiveRuntime


def test_missing_frozen_step_fails_closed_without_reselecting(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.jsonl"
    recorder = TrajectoryRecorder(trajectory)
    recorder.start("trajectory", "case", "task", "swe_lite", "model")
    recorder.record_step(TrajectoryStep(
        step_id="retained", step_index=1, timestamp="", action_type="shell",
        action_content="pwd", observation="/repo",
    ))
    recorder.finish(False)

    location = SimpleNamespace(error_step_id="discarded", error_step=2)
    runtime = object.__new__(NewL2LiveRuntime)
    evidence = runtime._evidence(location, None, trajectory)

    assert location.error_step_id == "discarded"
    assert location.error_step == 2
    assert not evidence.mi_probe_ran
    assert not evidence.skill_retrieval_ran
    assert not evidence.automatic_redo_ready
    assert evidence.mi_calibration["skip_reason"] == "frozen_step_not_persisted"
