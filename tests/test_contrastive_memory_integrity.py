"""Integrity tests for formal train-only contrastive memory."""

import json

from mica.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mica.critical_agent.contrastive_memory import ContrastiveMemory


def test_official_recovery_overrides_exported_failure_and_records_provenance(tmp_path):
    trajectory = tmp_path / "replay.jsonl"
    recorder = TrajectoryRecorder(trajectory)
    recorder.start(
        trajectory_id="replay-1",
        task_id="repo__issue-1",
        task_description="Fix the issue",
        benchmark="swebench_official_openhands",
        model="Qwen3.6-35B-A3B",
    )
    recorder.record_step(
        TrajectoryStep.create(
            step_index=1,
            action_type="terminal",
            action_content="pytest -q",
            observation="1 passed",
        )
    )
    # Reproduces the historical bug: replay metadata can remain false even
    # after the external official validator has accepted the recovery.
    recorder.finish(success=False, final_patch="diff --git a/a.py b/a.py")

    provenance = {
        "branch": "ca_recovered",
        "task_id": "repo__issue-1",
        "validation_protocol": "official_instance_image_v1",
    }
    memory = ContrastiveMemory(str(tmp_path / "memory"))
    memory.add_trajectory(
        str(trajectory),
        success=True,
        provenance=provenance,
    )

    artifact = json.loads((tmp_path / "memory/replay-1.json").read_text())
    assert artifact["success"] is True
    assert artifact["provenance"] == provenance

    reloaded = ContrastiveMemory(str(tmp_path / "memory"))
    assert reloaded._entries[0].success is True
    assert reloaded._entries[0].provenance == provenance


def test_frozen_artifact_schema_version_is_backward_compatible(tmp_path):
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    payload = {
        "trajectory_id": "frozen-trajectory",
        "task_id": "repo__case-1",
        "task_type": "swebench_official_openhands",
        "success": True,
        "key_steps": [],
        "internal_states": {},
        "final_patch": "diff --git a/a b/a\n",
        "task_description": "test",
        "provenance": {"split_role": "train"},
        "artifact_schema_version": 2,
    }
    (memory_dir / "frozen-trajectory.json").write_text(json.dumps(payload))
    memory = ContrastiveMemory(str(memory_dir))
    assert memory._entries[0].artifact_schema_version == 2
    memory._save_entry(memory._entries[0])
    assert json.loads((memory_dir / "frozen-trajectory.json").read_text())[\
        "artifact_schema_version"
    ] == 2
