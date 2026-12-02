"""Unit tests for trajectory recorder and benchmark interface (no GPU, no Docker)."""

import json
import pytest
from pathlib import Path

from mica.act_agent.trajectory_recorder import (
    TrajectoryRecorder,
    TrajectoryStep,
    TrajectoryMeta,
)
from mica.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task
from mica.critical_agent.critical_agent import _normalize_significance_payload
from scripts.run_direct_llm_localization import _format_steps_plain


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def test_direct_locator_long_trajectory_respects_context_budget():
    steps = [
        TrajectoryStep.create(
            step_index=i,
            action_type="terminal",
            action_content="inspect and edit " + ("a" * 1000),
            observation="test output " + ("b" * 1000),
        )
        for i in range(1, 501)
    ]
    text = _format_steps_plain(steps)
    assert len(text) <= 90_000
    assert "Step 1 (terminal):" in text
    assert "Step 500 (terminal):" in text


def test_direct_locator_short_trajectory_keeps_normal_detail():
    step = TrajectoryStep.create(
        step_index=1,
        action_type="file_editor",
        action_content="specific-action-token",
        observation="specific-observation-token",
    )
    text = _format_steps_plain([step])
    assert "specific-action-token" in text
    assert "specific-observation-token" in text


def test_significance_schema_recovers_omitted_boolean():
    value = _normalize_significance_payload(
        {
            "step_id": "step-7",
            "mechanism": "The agent committed to the wrong API.",
            "error_type": "early_commitment",
            "confidence": 1.4,
            "quantitative_evidence": "entropy=0.9",
        }
    )
    assert value["is_significant"] is True
    assert value["identified_step_id"] == "step-7"
    assert value["confidence"] == 1.0
    assert value["quantitative_evidence"] == ["entropy=0.9"]


def test_significance_schema_is_complete_on_parse_failure():
    value = _normalize_significance_payload({})
    assert value["is_significant"] is False
    assert value["identified_step_id"] is None
    assert value["error_type"] == "other"
    assert value["confidence"] == 0.0

@pytest.fixture
def sample_trajectory_5steps(tmp_path):
    traj_path = tmp_path / "traj_5steps.jsonl"
    recorder = TrajectoryRecorder(traj_path)
    recorder.start("traj-001", "task-001", "Task description", "swebench_lite", "qwen3")
    for i in range(5):
        step = TrajectoryStep.create(
            step_index=i + 1,
            action_type="CmdRunAction",
            action_content=f"echo step_{i}",
            observation=f"step_{i}_output",
        )
        recorder.record_step(step)
    recorder.finish(success=False)
    return str(traj_path)


@pytest.fixture
def trajectory_with_patch(tmp_path):
    """轨迹包含 final_patch。"""
    traj_path = tmp_path / "traj_patch.jsonl"
    recorder = TrajectoryRecorder(traj_path)
    recorder.start("traj-002", "task-002", "Fix bug", "swebench_lite", "qwen3")
    step = TrajectoryStep.create(
        step_index=1,
        action_type="str_replace_editor",
        action_content="Replace old_code with new_code in utils.py",
        observation="File updated successfully",
    )
    recorder.record_step(step)
    patch = "--- a/utils.py\n+++ b/utils.py\n@@ -1,1 +1,1 @@\n-old_code\n+new_code\n"
    recorder.finish(success=True, final_patch=patch)
    return str(traj_path), patch


@pytest.fixture
def trajectory_with_observation_update(tmp_path):
    """轨迹的观测值通过 record_observation() 追加更新。"""
    traj_path = tmp_path / "traj_obs.jsonl"
    recorder = TrajectoryRecorder(traj_path)
    recorder.start("traj-003", "task-003", "Task", "swebench_lite", "qwen3")
    step = TrajectoryStep.create(
        step_index=1,
        action_type="CmdRunAction",
        action_content="pytest tests/",
        observation="",   # 空观测值，稍后更新
    )
    recorder.record_step(step)
    recorder.record_observation(step.step_id, "5 passed, 0 failed")
    recorder.finish(success=True)
    return str(traj_path), step.step_id


# ---------------------------------------------------------------------------
# TrajectoryRecorder — 基础读写
# ---------------------------------------------------------------------------

class TestTrajectoryReadWrite:
    def test_write_and_read(self, sample_trajectory_5steps):
        meta, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        assert isinstance(meta, TrajectoryMeta)
        assert meta.trajectory_id == "traj-001"
        assert meta.task_id == "task-001"
        assert meta.success is False
        assert meta.total_steps == 5
        assert len(steps) == 5

    def test_step_fields(self, sample_trajectory_5steps):
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        for i, step in enumerate(steps):
            assert step.step_id           # UUID, non-empty
            assert step.step_index == i + 1
            assert step.timestamp
            assert step.action_type == "CmdRunAction"
            assert f"step_{i}" in step.action_content

    def test_step_ids_unique(self, sample_trajectory_5steps):
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        ids = [s.step_id for s in steps]
        assert len(ids) == len(set(ids))

    def test_jsonl_format_all_lines_parseable(self, sample_trajectory_5steps):
        with open(sample_trajectory_5steps) as f:
            lines = f.readlines()
        # 1 meta + 5 steps + 1 finish = 7 lines minimum
        assert len(lines) >= 7
        for line in lines:
            data = json.loads(line)
            assert "record_type" in data

    def test_first_line_is_meta(self, sample_trajectory_5steps):
        with open(sample_trajectory_5steps) as f:
            first = json.loads(f.readline())
        assert first["record_type"] == "meta"
        assert first["trajectory_id"] == "traj-001"

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TrajectoryRecorder.load(str(tmp_path / "nonexistent.jsonl"))

    def test_raw_llm_output_and_metadata(self, tmp_path):
        traj_path = tmp_path / "t.jsonl"
        recorder = TrajectoryRecorder(traj_path)
        recorder.start("t", "tid", "desc", "swebench_lite", "qwen3")
        step = TrajectoryStep.create(
            step_index=1,
            action_type="FileReadAction",
            action_content="utils.py",
            observation="def sort(d): ...",
            raw_llm_output="<thinking>read first</thinking>",
            metadata={"token_count": 100},
        )
        recorder.record_step(step)
        recorder.finish(success=True)
        _, steps = TrajectoryRecorder.load(str(traj_path))
        assert steps[0].raw_llm_output == "<thinking>read first</thinking>"
        assert steps[0].metadata["token_count"] == 100


# ---------------------------------------------------------------------------
# TrajectoryMeta.final_patch — 0.2.4 新字段
# ---------------------------------------------------------------------------

class TestFinalPatch:
    def test_final_patch_persisted_and_loaded(self, trajectory_with_patch):
        traj_path, expected_patch = trajectory_with_patch
        meta, _ = TrajectoryRecorder.load(traj_path)
        assert meta.final_patch == expected_patch

    def test_final_patch_empty_by_default(self, sample_trajectory_5steps):
        meta, _ = TrajectoryRecorder.load(sample_trajectory_5steps)
        assert meta.final_patch == ""

    def test_finish_record_contains_patch(self, trajectory_with_patch):
        traj_path, patch = trajectory_with_patch
        with open(traj_path) as f:
            lines = [json.loads(l) for l in f]
        finish = next(l for l in lines if l["record_type"] == "finish")
        assert finish["final_patch"] == patch

    def test_success_true_with_patch(self, trajectory_with_patch):
        traj_path, _ = trajectory_with_patch
        meta, _ = TrajectoryRecorder.load(traj_path)
        assert meta.success is True


# ---------------------------------------------------------------------------
# record_observation() — 观测值持久化修复
# ---------------------------------------------------------------------------

class TestObservationUpdate:
    def test_observation_update_applied_on_load(self, trajectory_with_observation_update):
        traj_path, step_id = trajectory_with_observation_update
        _, steps = TrajectoryRecorder.load(traj_path)
        assert steps[0].step_id == step_id
        assert steps[0].observation == "5 passed, 0 failed"

    def test_observation_update_record_in_jsonl(self, trajectory_with_observation_update):
        traj_path, step_id = trajectory_with_observation_update
        with open(traj_path) as f:
            lines = [json.loads(l) for l in f]
        update_records = [l for l in lines if l["record_type"] == "observation_update"]
        assert len(update_records) == 1
        assert update_records[0]["step_id"] == step_id
        assert update_records[0]["observation"] == "5 passed, 0 failed"

    def test_step_written_before_observation_update(self, trajectory_with_observation_update):
        """步骤记录必须在观测更新记录之前出现。"""
        traj_path, step_id = trajectory_with_observation_update
        with open(traj_path) as f:
            lines = [json.loads(l) for l in f]
        step_idx = next(i for i, l in enumerate(lines) if l["record_type"] == "step")
        obs_idx = next(i for i, l in enumerate(lines) if l["record_type"] == "observation_update")
        assert step_idx < obs_idx

    def test_multiple_observation_updates(self, tmp_path):
        traj_path = tmp_path / "t.jsonl"
        recorder = TrajectoryRecorder(traj_path)
        recorder.start("t", "task", "desc", "swebench", "model")
        step_ids = []
        for i in range(3):
            step = TrajectoryStep.create(i + 1, "CmdRunAction", f"cmd_{i}", "")
            recorder.record_step(step)
            step_ids.append(step.step_id)
        for sid, obs in zip(step_ids, ["out_0", "out_1", "out_2"]):
            recorder.record_observation(sid, obs)
        recorder.finish(success=True)

        _, steps = TrajectoryRecorder.load(str(traj_path))
        assert [s.observation for s in steps] == ["out_0", "out_1", "out_2"]

    def test_observation_update_unknown_step_is_ignored(self, tmp_path):
        """对不存在的 step_id 的更新不应引发异常。"""
        traj_path = tmp_path / "t.jsonl"
        recorder = TrajectoryRecorder(traj_path)
        recorder.start("t", "task", "desc", "swebench", "model")
        step = TrajectoryStep.create(1, "CmdRunAction", "cmd", "original")
        recorder.record_step(step)
        recorder.record_observation("nonexistent-step-id", "ignored")
        recorder.finish(success=True)

        _, steps = TrajectoryRecorder.load(str(traj_path))
        assert steps[0].observation == "original"


# ---------------------------------------------------------------------------
# pre_action_state_path — vLLM-Hook snapshot 字段
# ---------------------------------------------------------------------------

class TestPreActionStatePath:
    def test_state_path_stored_and_loaded(self, tmp_path):
        traj_path = tmp_path / "t.jsonl"
        recorder = TrajectoryRecorder(traj_path)
        recorder.start("t", "task", "desc", "swebench", "model")
        step = TrajectoryStep.create(
            step_index=1,
            action_type="CmdRunAction",
            action_content="cmd",
            observation="output",
            pre_action_state_path="/tmp/mica_hooks/run_abc123",
        )
        recorder.record_step(step)
        recorder.finish(success=True)

        _, steps = TrajectoryRecorder.load(str(traj_path))
        assert steps[0].pre_action_state_path == "/tmp/mica_hooks/run_abc123"

    def test_state_path_is_none_by_default(self, sample_trajectory_5steps):
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        assert all(s.pre_action_state_path is None for s in steps)


# ---------------------------------------------------------------------------
# BaseBenchmark — 接口合规性
# ---------------------------------------------------------------------------

class TestBaseBenchmarkInterface:
    """验证 BaseBenchmark 的契约：子类必须实现三个抽象方法。"""

    def test_abstract_methods_enforced(self):
        with pytest.raises(TypeError):
            BaseBenchmark()  # type: ignore[abstract]

    def test_concrete_subclass_works(self, tmp_path):
        class DummyBench(BaseBenchmark):
            name = "dummy"

            def get_train_tasks(self):
                return [Task("t1", "desc1", {}), Task("t2", "desc2", {})]

            def get_test_tasks(self):
                return [Task("t3", "desc3", {})]

            def evaluate(self, task, trajectory_path):
                return BenchmarkResult(task.task_id, "", trajectory_path, True, 1, {})

        bench = DummyBench(data_dir=str(tmp_path),
                           splits_file=str(tmp_path / "splits.json"))
        assert len(bench.get_train_tasks()) == 2
        assert len(bench.get_test_tasks()) == 1
        result = bench.evaluate(Task("t1", "d", {}), "traj.jsonl")
        assert result.success

    def test_save_and_load_splits(self, tmp_path):
        class DummyBench(BaseBenchmark):
            name = "dummy"
            def get_train_tasks(self): return []
            def get_test_tasks(self): return []
            def evaluate(self, task, path): ...

        bench = DummyBench(data_dir=str(tmp_path),
                           splits_file=str(tmp_path / "splits.json"))
        train_ids = [f"task_{i}" for i in range(10)]
        test_ids = [f"task_{i}" for i in range(10, 14)]
        bench.save_splits(train_ids, test_ids)

        loaded_train, loaded_test = bench.load_splits()
        assert loaded_train == train_ids
        assert loaded_test == test_ids

    def test_splits_json_format(self, tmp_path):
        class DummyBench(BaseBenchmark):
            name = "dummy"
            def get_train_tasks(self): return []
            def get_test_tasks(self): return []
            def evaluate(self, task, path): ...

        bench = DummyBench(data_dir=str(tmp_path),
                           splits_file=str(tmp_path / "splits.json"))
        bench.save_splits(["a", "b"], ["c"])

        with open(tmp_path / "splits.json") as f:
            data = json.load(f)
        assert set(data) == {"train", "test"}
        assert data["train"] == ["a", "b"]
        assert data["test"] == ["c"]


# ---------------------------------------------------------------------------
# SWEBenchLite — 不需要 swebench 包的单元测试
# ---------------------------------------------------------------------------

class TestSWEBenchLiteUnit:
    def _make_task_cache(self, tmp_path: Path, n: int = 20) -> Path:
        """在 tmp_path/data/ 生成 swebench_lite_tasks.json 缓存。"""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        tasks = [
            {
                "instance_id": f"repo__proj-{i:04d}",
                "repo": f"org/repo_{i}",
                "problem_statement": f"Fix bug #{i} in module_{i}.py",
                "hints_text": "",
                "FAIL_TO_PASS": json.dumps([f"tests/test_mod_{i}.py::test_fix"]),
                "PASS_TO_PASS": "[]",
                "test_patch": "",
                "patch": f"--- a/module_{i}.py\n+++ b/module_{i}.py\n@@ -1 +1 @@\n-bug\n+fix\n",
            }
            for i in range(n)
        ]
        cache_file = data_dir / "swebench_lite_tasks.json"
        with open(cache_file, "w") as f:
            json.dump(tasks, f)
        return data_dir

    def test_load_from_cache(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=20)
        bench = SWEBenchLite(
            data_dir=str(data_dir),
            splits_file=str(data_dir / "splits.json"),
            train_size=14,
            test_size=6,
            random_seed=42,
        )
        tasks = bench._load_tasks()
        assert len(tasks) == 20
        assert tasks[0].task_id == "repo__proj-0000"

    def test_splits_created_with_correct_sizes(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=20)
        bench = SWEBenchLite(
            data_dir=str(data_dir),
            splits_file=str(data_dir / "splits.json"),
            train_size=14,
            test_size=6,
            random_seed=42,
        )
        train = bench.get_train_tasks()
        test = bench.get_test_tasks()
        assert len(train) == 14
        assert len(test) == 6
        # 无重叠
        train_ids = {t.task_id for t in train}
        test_ids = {t.task_id for t in test}
        assert not train_ids & test_ids

    def test_splits_are_deterministic(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=20)
        splits_file = str(data_dir / "splits.json")

        bench1 = SWEBenchLite(data_dir=str(data_dir), splits_file=splits_file,
                               train_size=14, test_size=6, random_seed=42)
        bench1._ensure_splits()
        ids1 = bench1._train_ids[:]

        bench2 = SWEBenchLite(data_dir=str(data_dir), splits_file=splits_file,
                               train_size=14, test_size=6, random_seed=42)
        bench2._load_tasks()
        bench2._ensure_splits()
        ids2 = bench2._train_ids[:]

        assert ids1 == ids2

    def test_splits_file_persisted(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=20)
        splits_file = data_dir / "splits.json"
        bench = SWEBenchLite(data_dir=str(data_dir), splits_file=str(splits_file),
                              train_size=14, test_size=6, random_seed=42)
        bench.get_train_tasks()
        assert splits_file.exists()
        with open(splits_file) as f:
            data = json.load(f)
        assert len(data["train"]) == 14
        assert len(data["test"]) == 6

    def test_format_description_includes_repo_and_issue(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=5)
        bench = SWEBenchLite(data_dir=str(data_dir), splits_file=str(data_dir / "splits.json"))
        tasks = bench._load_tasks()
        desc = tasks[0].description
        assert "Repository:" in desc
        assert "Issue:" in desc

    def test_evaluate_returns_failure_on_empty_patch(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=5)
        bench = SWEBenchLite(data_dir=str(data_dir), splits_file=str(data_dir / "splits.json"))
        tasks = bench._load_tasks()

        # 创建一个没有 final_patch 的轨迹
        traj_path = tmp_path / "empty_patch.jsonl"
        recorder = TrajectoryRecorder(traj_path)
        recorder.start("traj-empty", tasks[0].task_id, "desc", "swebench_lite", "model")
        recorder.record_step(TrajectoryStep.create(1, "CmdRunAction", "cmd", "out"))
        recorder.finish(success=True, final_patch="")  # 空 patch

        result = bench.evaluate(tasks[0], str(traj_path))
        assert not result.success
        assert result.metadata.get("reason") == "empty_patch" or result.metadata.get("patch_bytes") == 0

    def test_extract_patch_from_steps(self, tmp_path):
        from mica.benchmark.swebench_interface import SWEBenchLite
        data_dir = self._make_task_cache(tmp_path, n=5)
        bench = SWEBenchLite(data_dir=str(data_dir), splits_file=str(data_dir / "splits.json"))

        steps = [
            TrajectoryStep.create(1, "CmdRunAction", "cmd", "normal output"),
            TrajectoryStep.create(2, "str_replace", "replace", "--- a/f.py\n+++ b/f.py\n@@"),
        ]
        patch = bench._extract_patch_from_steps(steps)
        assert "@@" in patch


# ---------------------------------------------------------------------------
# [0.3] StepLevelReplayEngine — SandboxState 基础测试
# ---------------------------------------------------------------------------


class TestSandboxState:
    """SandboxState dataclass 字段与 has_snapshot() 行为。"""

    def test_has_snapshot_false_when_empty(self):
        from mica.act_agent.replay_engine import SandboxState
        state = SandboxState(
            trajectory_id="t", task_id="t", task_description="d",
            benchmark="swebench", model="q",
            intervention_step_id="s", prefix_steps=[],
        )
        assert not state.has_snapshot()

    def test_has_snapshot_true_when_bytes(self):
        from mica.act_agent.replay_engine import SandboxState
        state = SandboxState(
            trajectory_id="t", task_id="t", task_description="d",
            benchmark="swebench", model="q",
            intervention_step_id="s", prefix_steps=[],
            workspace_snapshot=b"fake_tarball_data",
        )
        assert state.has_snapshot()

    def test_prefix_steps_stored(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        state = engine.replay_until(sample_trajectory_5steps, steps[2].step_id)
        assert len(state.prefix_steps) == 2
        assert state.prefix_steps[0].step_id == steps[0].step_id
        assert state.prefix_steps[1].step_id == steps[1].step_id

    def test_intervention_step_id_stored(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        target = steps[3].step_id
        state = engine.replay_until(sample_trajectory_5steps, target)
        assert state.intervention_step_id == target

    def test_invalid_step_id_raises(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        with pytest.raises(ValueError, match="not found"):
            engine.replay_until(sample_trajectory_5steps, "nonexistent-step-id")

    def test_replay_until_first_step_gives_empty_prefix(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        meta, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[0].step_id)
        assert len(state.prefix_steps) == 0
        assert state.task_id == meta.task_id
        assert state.trajectory_id == meta.trajectory_id

    def test_replay_until_last_step_gives_four_prefix(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[4].step_id)
        assert len(state.prefix_steps) == 4

    def test_created_at_is_populated(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[1].step_id)
        assert state.created_at  # non-empty ISO timestamp


# ---------------------------------------------------------------------------
# [0.3] Workspace snapshot / restore
# ---------------------------------------------------------------------------


class TestWorkspaceSnapshot:
    """_snapshot_workspace / _restore_workspace 逻辑（无 Docker 依赖）。"""

    def test_snapshot_returns_non_empty_bytes(self, tmp_path):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "main.py").write_text("print('hello')")
        (ws / "utils.py").write_text("def add(a, b): return a + b")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        snapshot = engine._snapshot_workspace(ws)
        assert isinstance(snapshot, bytes)
        assert len(snapshot) > 0

    def test_snapshot_excludes_git_dir(self, tmp_path):
        import io as _io
        import tarfile as tf
        from mica.act_agent.replay_engine import StepLevelReplayEngine

        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "code.py").write_text("x = 1")
        git_dir = ws / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text("ref: refs/heads/main")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        snapshot = engine._snapshot_workspace(ws)

        buf = _io.BytesIO(snapshot)
        with tf.open(fileobj=buf, mode="r:gz") as tar:
            names = tar.getnames()
        assert not any(".git" in n for n in names)
        assert "code.py" in names

    def test_snapshot_excludes_pycache(self, tmp_path):
        import io as _io
        import tarfile as tf
        from mica.act_agent.replay_engine import StepLevelReplayEngine

        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "app.py").write_text("pass")
        pycache = ws / "__pycache__"
        pycache.mkdir()
        (pycache / "app.cpython-311.pyc").write_bytes(b"\x00\x01\x02")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        snapshot = engine._snapshot_workspace(ws)

        buf = _io.BytesIO(snapshot)
        with tf.open(fileobj=buf, mode="r:gz") as tar:
            names = tar.getnames()
        assert not any("__pycache__" in n for n in names)
        assert "app.py" in names

    def test_restore_recovers_files(self, tmp_path):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "main.py").write_text("def main(): pass")
        (ws / "utils.py").write_text("def helper(): pass")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        snapshot = engine._snapshot_workspace(ws)

        # Corrupt the workspace
        (ws / "main.py").write_text("CORRUPTED")
        (ws / "utils.py").unlink()

        engine._restore_workspace(ws, snapshot)
        assert (ws / "main.py").read_text() == "def main(): pass"
        assert (ws / "utils.py").read_text() == "def helper(): pass"

    def test_restore_empty_snapshot_is_noop(self, tmp_path):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "file.py").write_text("original content")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        engine._restore_workspace(ws, b"")  # empty → no-op
        assert (ws / "file.py").read_text() == "original content"

    def test_snapshot_restore_roundtrip(self, tmp_path):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        ws_orig = tmp_path / "orig"
        ws_orig.mkdir()
        (ws_orig / "a.txt").write_text("aaa")
        (ws_orig / "b.txt").write_text("bbb")
        subdir = ws_orig / "src"
        subdir.mkdir()
        (subdir / "c.txt").write_text("ccc")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        snapshot = engine._snapshot_workspace(ws_orig)

        ws_new = tmp_path / "restored"
        ws_new.mkdir()
        engine._restore_workspace(ws_new, snapshot)

        assert (ws_new / "a.txt").read_text() == "aaa"
        assert (ws_new / "b.txt").read_text() == "bbb"
        assert (ws_new / "src" / "c.txt").read_text() == "ccc"

    def test_replay_until_with_workspace_snapshot(self, tmp_path, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "solution.py").write_text("# solution")

        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(
            sample_trajectory_5steps, steps[2].step_id, workspace=str(ws)
        )
        assert state.has_snapshot()
        assert state.workspace_path == str(ws)


# ---------------------------------------------------------------------------
# [0.3] 确定性重放一致性测试（≥ 95% consistency）
# ---------------------------------------------------------------------------


class TestReplayConsistency:
    """确定性重放：相同轨迹两次重放，结果完全一致。"""

    def test_prefix_steps_are_deterministic(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        target = steps[3].step_id

        state1 = engine.replay_until(sample_trajectory_5steps, target)
        state2 = engine.replay_until(sample_trajectory_5steps, target)

        assert len(state1.prefix_steps) == len(state2.prefix_steps)
        for s1, s2 in zip(state1.prefix_steps, state2.prefix_steps):
            assert s1.step_id == s2.step_id
            assert s1.action_content == s2.action_content
            assert s1.observation == s2.observation

    def test_prefix_steps_100pct_consistent_across_all_steps(self, sample_trajectory_5steps):
        """所有可能干预点的 prefix steps 都完全一致（覆盖 ≥ 95% 要求）。"""
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        total_checks = 0
        consistent = 0
        for step in steps:
            state_a = engine.replay_until(sample_trajectory_5steps, step.step_id)
            state_b = engine.replay_until(sample_trajectory_5steps, step.step_id)
            ids_a = [s.step_id for s in state_a.prefix_steps]
            ids_b = [s.step_id for s in state_b.prefix_steps]
            total_checks += 1
            if ids_a == ids_b:
                consistent += 1

        assert total_checks > 0
        consistency_rate = consistent / total_checks
        assert consistency_rate >= 0.95, f"Consistency {consistency_rate:.1%} < 95%"

    def test_format_prefix_summary_is_deterministic(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        summary1 = engine._format_prefix_summary(steps[:3])
        summary2 = engine._format_prefix_summary(steps[:3])
        assert summary1 == summary2

    def test_prefix_summary_contains_step_info(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        summary = engine._format_prefix_summary(steps[:3])
        assert "CmdRunAction" in summary
        assert "Step 1" in summary

    def test_empty_prefix_summary(self):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        summary = engine._format_prefix_summary([])
        assert "no steps" in summary.lower()

    def test_prefix_summary_includes_observation(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        engine = StepLevelReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)

        summary = engine._format_prefix_summary(steps[:2])
        assert "step_0_output" in summary  # observation from fixture


# ---------------------------------------------------------------------------
# [0.3] inject_and_continue — SDK 不可用时优雅降级
# ---------------------------------------------------------------------------


class TestInjectAndContinue:
    """inject_and_continue 在无 SDK 时返回失败 TaskResult（不抛异常）。"""

    def test_sdk_unavailable_returns_failed_task_result(
        self, tmp_path, sample_trajectory_5steps
    ):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        from mica.act_agent.act_agent import TaskResult
        import unittest.mock as mock

        engine = StepLevelReplayEngine(
            config={"model": "test-model"},
            trajectory_dir=str(tmp_path),
        )
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[2].step_id)

        # Simulate SDK unavailability by patching _run_injection
        def fake_run_injection(**kwargs):
            return TaskResult(
                task_id=kwargs["state"].task_id,
                trajectory_id=kwargs["trajectory_id"],
                trajectory_path=str(kwargs["trajectory_path"]),
                success=False,
                total_steps=0,
                error="OpenHands SDK not available: No module named 'openhands.sdk'",
            )

        with mock.patch.object(engine, "_run_injection", side_effect=fake_run_injection):
            result = engine.inject_and_continue(
                state=state,
                intervention="skip this step and try a different approach",
            )

        assert result.task_id == state.task_id
        assert result.success is False
        assert result.error is not None
        assert "not available" in result.error

    def test_inject_and_continue_creates_trajectory_path(
        self, tmp_path, sample_trajectory_5steps
    ):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        from mica.act_agent.act_agent import TaskResult
        import unittest.mock as mock

        engine = StepLevelReplayEngine(
            config={"model": "test-model"},
            trajectory_dir=str(tmp_path),
        )
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[1].step_id)

        captured = {}

        def fake_run_injection(**kwargs):
            captured["trajectory_path"] = kwargs["trajectory_path"]
            captured["trajectory_id"] = kwargs["trajectory_id"]
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=kwargs["trajectory_id"],
                trajectory_path=str(kwargs["trajectory_path"]),
                success=False,
                total_steps=0,
                error=None,
            )

        with mock.patch.object(engine, "_run_injection", side_effect=fake_run_injection):
            result = engine.inject_and_continue(state=state, intervention="skip")

        # New trajectory path should be in output_dir (tmp_path)
        assert str(tmp_path) in result.trajectory_path
        assert "replay_" in Path(result.trajectory_path).name
        assert captured["trajectory_id"]  # non-empty UUID

    def test_inject_and_continue_passes_intervention_in_message(
        self, tmp_path, sample_trajectory_5steps
    ):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        from mica.act_agent.act_agent import TaskResult
        import unittest.mock as mock

        engine = StepLevelReplayEngine(
            config={"model": "test-model"},
            trajectory_dir=str(tmp_path),
        )
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[0].step_id)

        captured_msg = {}

        def fake_run_injection(**kwargs):
            captured_msg["msg"] = kwargs["continuation_msg"]
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=str("x"),
                trajectory_path="",
                success=False,
                total_steps=0,
            )

        intervention_text = "USE A DIFFERENT STRATEGY: write unit tests first"
        with mock.patch.object(engine, "_run_injection", side_effect=fake_run_injection):
            engine.inject_and_continue(state=state, intervention=intervention_text)

        assert intervention_text in captured_msg["msg"]
        assert state.task_description in captured_msg["msg"]

    def test_workspace_override_retargets_stale_container_paths(
        self, tmp_path, sample_trajectory_5steps
    ):
        from mica.act_agent.replay_engine import StepLevelReplayEngine
        from mica.act_agent.act_agent import TaskResult
        import unittest.mock as mock

        engine = StepLevelReplayEngine(
            config={"model": "test-model"}, trajectory_dir=str(tmp_path)
        )
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        state = engine.replay_until(sample_trajectory_5steps, steps[1].step_id)
        state.task_description = "Edit /workspace/repo/parser.py"
        state.prefix_steps[0].observation = (
            "old checkout /new_disk1/user/docker-data/overlay2/"
            + "a" * 64
            + "/diff/testbed/parser.py"
        )
        fresh = tmp_path / "fresh_repo"
        captured = {}

        def fake_run_injection(**kwargs):
            captured.update(kwargs)
            return TaskResult(
                task_id=state.task_id,
                trajectory_id="x",
                trajectory_path="",
                success=False,
                total_steps=0,
            )

        with mock.patch.object(engine, "_run_injection", side_effect=fake_run_injection):
            engine.inject_and_continue(
                state=state,
                intervention="retry",
                workspace_override=str(fresh),
            )

        message = captured["continuation_msg"]
        assert str(fresh.resolve()) in message
        assert "/workspace/repo" not in message
        assert "/overlay2/" not in message
        assert captured["workspace"] == str(fresh)


def test_fail_to_pass_rejects_missing_test_patch(monkeypatch, tmp_path):
    from mica.act_agent.act_agent import ActAgent

    agent = object.__new__(ActAgent)
    monkeypatch.setattr(agent, "_apply_test_patch", lambda *_: [])
    monkeypatch.setattr(
        agent,
        "_run_fail_to_pass_tests",
        lambda *_: (_ for _ in ()).throw(AssertionError("must not run without tests")),
    )
    assert not agent._check_success_via_tests(
        str(tmp_path), ["tests/test_parser.py::test_fix"], test_patch="invalid patch"
    )


# ---------------------------------------------------------------------------
# [0.3] ReplayResult + 旧版 ReplayEngine 回归测试
# ---------------------------------------------------------------------------


class TestReplayResultAndLegacyEngine:
    """ReplayResult dataclass 与 ReplayEngine 回归检查。"""

    def test_replay_result_default_error_is_none(self):
        from mica.act_agent.replay_engine import ReplayResult
        r = ReplayResult(
            original_trajectory_id="orig-123",
            intervention_step_id="step-456",
            intervention_type="skip",
            new_trajectory_path="/tmp/replay.jsonl",
            success=True,
            total_steps=10,
        )
        assert r.intervention_step_id == "step-456"
        assert r.error is None

    def test_legacy_engine_invalid_step_id_raises(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import ReplayEngine
        engine = ReplayEngine(config={"model": "test-model"})
        with pytest.raises(ValueError, match="not found"):
            engine.replay_with_intervention(
                trajectory_path=sample_trajectory_5steps,
                intervention_step_id="nonexistent-id",
            )

    def test_legacy_format_prefix_summary_empty(self):
        from mica.act_agent.replay_engine import ReplayEngine
        engine = ReplayEngine(config={"model": "test-model"})
        summary = engine._format_prefix_summary([])
        assert "no steps" in summary.lower()

    def test_legacy_format_prefix_summary_non_empty(self, sample_trajectory_5steps):
        from mica.act_agent.replay_engine import ReplayEngine
        engine = ReplayEngine(config={"model": "test-model"})
        _, steps = TrajectoryRecorder.load(sample_trajectory_5steps)
        summary = engine._format_prefix_summary(steps[:2])
        assert "Step 1" in summary
        assert "CmdRunAction" in summary
