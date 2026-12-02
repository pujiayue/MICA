from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from mica.evaluation.workspace_checkpoint import (
    AgentRuntimeSnapshot,
    FullTransactionalCheckpoint,
    GitWorkspaceCheckpoint,
    RemoteGitWorkspaceCheckpoint,
)
from mica.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep


def _run(root: Path, *args: str) -> None:
    subprocess.run(args, cwd=root, check=True, capture_output=True)


def test_formal_l2_checkpoint_restores_exact_pre_step_workspace(tmp_path: Path) -> None:
    _run(tmp_path, "git", "init", "-q")
    _run(tmp_path, "git", "config", "user.email", "test@example.com")
    _run(tmp_path, "git", "config", "user.name", "Test")
    tracked = tmp_path / "tracked.py"
    tracked.write_text("base\n", encoding="utf-8")
    _run(tmp_path, "git", "add", "tracked.py")
    _run(tmp_path, "git", "commit", "-qm", "base")

    # State produced by earlier correct steps must survive the rollback.
    tracked.write_text("correct earlier change\n", encoding="utf-8")
    prior_untracked = tmp_path / "notes.txt"
    prior_untracked.write_text("prior state\n", encoding="utf-8")
    checkpoint = GitWorkspaceCheckpoint.capture(tmp_path)

    # Simulate the current erroneous tool step.
    tracked.write_text("bad current change\n", encoding="utf-8")
    prior_untracked.write_text("bad overwrite\n", encoding="utf-8")
    (tmp_path / "created_by_bad_step.txt").write_text("bad\n", encoding="utf-8")
    _run(tmp_path, "git", "add", "created_by_bad_step.txt")

    checkpoint.restore()
    assert tracked.read_text(encoding="utf-8") == "correct earlier change\n"
    assert prior_untracked.read_text(encoding="utf-8") == "prior state\n"
    assert not (tmp_path / "created_by_bad_step.txt").exists()


@dataclass
class _CommandResult:
    exit_code: int
    stdout: str
    stderr: str


class _FakeRemoteWorkspace:
    def execute_command(self, command, cwd=None, timeout=60.0):
        result = subprocess.run(
            ["bash", "-lc", command], cwd=cwd, text=True,
            capture_output=True, timeout=timeout, check=False,
        )
        return _CommandResult(result.returncode, result.stdout, result.stderr)


def test_formal_l2_remote_checkpoint_restores_case_container_tree(tmp_path: Path) -> None:
    _run(tmp_path, "git", "init", "-q")
    _run(tmp_path, "git", "config", "user.email", "test@example.com")
    _run(tmp_path, "git", "config", "user.name", "Test")
    tracked = tmp_path / "tracked.py"
    tracked.write_text("base\n", encoding="utf-8")
    _run(tmp_path, "git", "add", "tracked.py")
    _run(tmp_path, "git", "commit", "-qm", "base")

    tracked.write_text("correct earlier change\n", encoding="utf-8")
    prior_untracked = tmp_path / "notes.txt"
    prior_untracked.write_text("prior state\n", encoding="utf-8")
    checkpoint = RemoteGitWorkspaceCheckpoint.capture(
        _FakeRemoteWorkspace(), str(tmp_path)
    )

    tracked.write_text("bad current change\n", encoding="utf-8")
    prior_untracked.write_text("bad overwrite\n", encoding="utf-8")
    (tmp_path / "created_by_bad_step.txt").write_text("bad\n", encoding="utf-8")
    checkpoint.restore()

    assert tracked.read_text(encoding="utf-8") == "correct earlier change\n"
    assert prior_untracked.read_text(encoding="utf-8") == "prior state\n"
    assert not (tmp_path / "created_by_bad_step.txt").exists()


class _Events(list):
    pass


class _State:
    def __init__(self):
        self.events = _Events()
        self.agent_state = {"task_tracker": {"done": ["inspect"]}}


class _Conversation:
    def __init__(self):
        self.state = _State()


class _Restorer:
    def __init__(self, ready=True):
        self.ready = ready
        self.restored = False

    def preflight_restore(self, snapshot):
        return {name: self.ready for name in (
            "conversation", "action_observation", "tool_state", "cursor", "budget",
        )}

    def restore_conversation(self, snapshot):
        self.restored = True
        return {name: True for name in (
            "conversation", "action_observation", "tool_state", "cursor", "budget",
        )}


class _WorkspaceCheckpoint:
    def __init__(self):
        self.calls = 0

    def restore(self):
        self.calls += 1


def test_full_transaction_preflights_runtime_before_touching_workspace():
    conversation = _Conversation()
    snapshot = AgentRuntimeSnapshot.capture(
        conversation=conversation,
        action_observation_history=(),
        tool_state={"agent_state": {}, "probe_state": {}},
        execution_cursor=1,
        remaining_step_budget=500,
        remaining_token_budget=None,
    )
    workspace = _WorkspaceCheckpoint()
    restorer = _Restorer(ready=False)
    transaction = FullTransactionalCheckpoint(1, workspace, snapshot, restorer)
    assert not any(transaction.restore().values())
    assert workspace.calls == 0
    assert not restorer.restored


def test_trajectory_recorder_transactionally_drops_failed_suffix(tmp_path: Path):
    path = tmp_path / "trajectory.jsonl"
    recorder = TrajectoryRecorder(path)
    recorder.start("trajectory", "case", "task", "swebench_lite", "model")
    first = TrajectoryStep.create(1, "terminal", "inspect", "ok")
    second = TrajectoryStep.create(2, "file_editor", "bad edit", "failed")
    recorder.record_step(first)
    recorder.record_step(second)
    recorder.restore_prefix([first])
    corrected = TrajectoryStep.create(2, "file_editor", "corrected edit", "ok")
    recorder.record_step(corrected)
    recorder.finish(True, "patch")
    meta, steps = TrajectoryRecorder.load(path)
    assert [step.action_content for step in steps] == ["inspect", "corrected edit"]
    assert meta.total_steps == 2
