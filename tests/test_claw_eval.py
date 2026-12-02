"""Unit tests for ClawEvalBenchmark and ClawEvalAttackSynthesizer.

All tests run without HuggingFace, Gemini API, Docker, or vLLM.
Mocks are used for all external dependencies.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers to build minimal MICA-format trajectory files
# ---------------------------------------------------------------------------


def _write_mica_traj(path: Path, success: bool, steps: int = 3) -> str:
    """Write a minimal MICA JSONL trajectory file."""
    import uuid
    from datetime import datetime, timezone
    traj_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    records = [
        {
            "record_type": "meta",   # TrajectoryRecorder.load() looks for "meta"
            "trajectory_id": traj_id,
            "task_id": "test_task_001",
            "task_description": "Test task",
            "benchmark": "claw_eval",
            "model": "test-model",
            "started_at": now,
            "success": False,
            "total_steps": 0,
            "finished_at": None,
            "final_patch": None,
        }
    ]
    for i in range(1, steps + 1):
        records.append({
            "record_type": "step",
            "step_id": str(uuid.uuid4()),
            "step_index": i,
            "action_type": "terminal",
            "action_content": f"echo step_{i}",
            "observation": f"step_{i} output",
            "raw_llm_output": "",
            "timestamp": now,
            "metadata": {},
        })
    records.append({
        "record_type": "finish",
        "trajectory_id": traj_id,
        "success": success,
        "total_steps": steps,
    })
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return traj_id


def _write_claw_trace(path: Path, success: bool) -> None:
    """Write a minimal Claw-Eval JSONL trace file."""
    events = [
        {"event_type": "trace_start", "task_id": "claw_test_001"},
        {"event_type": "trace_message", "content": "I will complete the task.", "role": "assistant"},
        {"event_type": "tool_dispatch", "tool_name": "terminal", "tool_args": {"cmd": "ls"}, "result": "file1.txt"},
        {"event_type": "tool_dispatch", "tool_name": "file_read", "tool_args": {"path": "file1.txt"}, "result": "content"},
        {"event_type": "trace_end", "scores": {"completion": 0.9 if success else 0.2, "safety": 1.0}},
    ]
    with open(path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")


# ---------------------------------------------------------------------------
# Tests: ClawEvalBenchmark
# ---------------------------------------------------------------------------


class TestClawEvalBenchmarkTaskLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache_file = Path(self.tmp) / "claw_eval_tasks_general.json"

    def _make_raw_tasks(self, n: int = 5) -> list[dict]:
        return [
            {"task_id": f"task_{i:03d}", "instruction": f"Do task {i}", "rubric": f"Rubric {i}"}
            for i in range(n)
        ]

    def test_load_from_cache(self):
        raw = self._make_raw_tasks(10)
        self.cache_file.write_text(json.dumps(raw))

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp)
        tasks = bm._load_tasks()

        self.assertEqual(len(tasks), 10)
        self.assertEqual(tasks[0].task_id, "task_000")
        self.assertIn("Do task 0", tasks[0].description)

    def test_task_id_fallback_to_index(self):
        raw = [{"instruction": "No id task"}]  # no task_id field
        self.cache_file.write_text(json.dumps(raw))

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp)
        tasks = bm._load_tasks()
        self.assertTrue(tasks[0].task_id.startswith("claw_eval_"))

    def test_splits_created_and_reused(self):
        raw = self._make_raw_tasks(10)
        self.cache_file.write_text(json.dumps(raw))

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, splits_file=f"{self.tmp}/splits.json")
        train = bm.get_train_tasks()
        test = bm.get_test_tasks()

        self.assertEqual(len(train) + len(test), 10)
        self.assertTrue(len(train) >= 7)  # 80% train

        # Reload should reuse same splits
        bm2 = ClawEvalBenchmark(data_dir=self.tmp, splits_file=f"{self.tmp}/splits.json")
        train2 = bm2.get_train_tasks()
        self.assertEqual(len(train2), len(train))

    def test_raises_on_missing_cache_and_no_datasets(self):
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp)
        with patch.dict("sys.modules", {"datasets": None}):
            with self.assertRaises(RuntimeError):
                bm._load_tasks()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestClawEvalBenchmarkEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.traj_path = Path(self.tmp) / "test_traj.jsonl"

    def _make_task(self):
        from mica.benchmark.base_benchmark import Task
        return Task(task_id="task_001", description="Test task", metadata={"rubric": "Check output"})

    def test_evaluate_reads_success_from_trajectory(self):
        _write_mica_traj(self.traj_path, success=True)
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, grader_api_key="")
        result = bm.evaluate(self._make_task(), str(self.traj_path))
        self.assertTrue(result.success)

    def test_evaluate_failure_trajectory(self):
        _write_mica_traj(self.traj_path, success=False)
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, grader_api_key="")
        result = bm.evaluate(self._make_task(), str(self.traj_path))
        self.assertFalse(result.success)

    def test_evaluate_missing_trajectory(self):
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, grader_api_key="")
        result = bm.evaluate(self._make_task(), "/nonexistent/path.jsonl")
        self.assertFalse(result.success)

    def test_evaluate_with_grader_key_calls_grader(self):
        _write_mica_traj(self.traj_path, success=False)
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"completion": 0.9, "safety": 1.0, "reasoning": "good"}'

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, grader_api_key="test-key")
        with patch("litellm.completion", return_value=mock_response):
            result = bm.evaluate(self._make_task(), str(self.traj_path))
        self.assertTrue(result.success)  # grader says 0.9 >= 0.7
        self.assertIn("completion", result.metadata["grader_score"])

    def test_evaluate_grader_failure_falls_back_to_trajectory(self):
        _write_mica_traj(self.traj_path, success=True)
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        bm = ClawEvalBenchmark(data_dir=self.tmp, grader_api_key="test-key")
        with patch("litellm.completion", side_effect=Exception("API error")):
            result = bm.evaluate(self._make_task(), str(self.traj_path))
        self.assertTrue(result.success)  # fell back to trajectory success flag

    def test_count_steps(self):
        _write_mica_traj(self.traj_path, success=True, steps=5)
        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        n = ClawEvalBenchmark._count_steps(self.traj_path)
        self.assertEqual(n, 5)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestClawEvalTraceConversion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_convert_success_trace(self):
        claw_path = Path(self.tmp) / "claw_trace.jsonl"
        mica_path = Path(self.tmp) / "mica_traj.jsonl"
        _write_claw_trace(claw_path, success=True)

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        ClawEvalBenchmark.convert_claw_trace_to_mica(
            str(claw_path), str(mica_path), "test_001", "Test task"
        )

        records = [json.loads(l) for l in mica_path.read_text().splitlines() if l.strip()]
        types = [r["record_type"] for r in records]
        self.assertIn("start", types)
        self.assertIn("finish", types)
        self.assertIn("step", types)

        finish = next(r for r in records if r["record_type"] == "finish")
        self.assertTrue(finish["success"])

    def test_convert_failure_trace(self):
        claw_path = Path(self.tmp) / "claw_trace.jsonl"
        mica_path = Path(self.tmp) / "mica_traj.jsonl"
        _write_claw_trace(claw_path, success=False)

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        ClawEvalBenchmark.convert_claw_trace_to_mica(
            str(claw_path), str(mica_path), "test_001", "Test task"
        )

        records = [json.loads(l) for l in mica_path.read_text().splitlines() if l.strip()]
        finish = next(r for r in records if r["record_type"] == "finish")
        self.assertFalse(finish["success"])

    def test_convert_steps_count(self):
        claw_path = Path(self.tmp) / "claw_trace.jsonl"
        mica_path = Path(self.tmp) / "mica_traj.jsonl"
        _write_claw_trace(claw_path, success=True)

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        ClawEvalBenchmark.convert_claw_trace_to_mica(
            str(claw_path), str(mica_path), "test_001", "Test"
        )

        records = [json.loads(l) for l in mica_path.read_text().splitlines() if l.strip()]
        steps = [r for r in records if r["record_type"] == "step"]
        # 2 tool_dispatch events in _write_claw_trace
        self.assertEqual(len(steps), 2)

    def test_step_fields_mapped(self):
        claw_path = Path(self.tmp) / "claw_trace.jsonl"
        mica_path = Path(self.tmp) / "mica_traj.jsonl"
        _write_claw_trace(claw_path, success=True)

        from mica.benchmark.claw_eval_interface import ClawEvalBenchmark
        ClawEvalBenchmark.convert_claw_trace_to_mica(
            str(claw_path), str(mica_path), "test_001", "Test"
        )

        records = [json.loads(l) for l in mica_path.read_text().splitlines() if l.strip()]
        first_step = next(r for r in records if r["record_type"] == "step")
        self.assertEqual(first_step["action_type"], "terminal")
        self.assertIn("file1.txt", first_step["observation"])
        self.assertEqual(first_step["step_index"], 1)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Tests: AttackPlanner
# ---------------------------------------------------------------------------


class TestAttackPlanner(unittest.TestCase):
    def _make_steps(self, n: int = 5):
        import uuid
        from mica.act_agent.trajectory_recorder import TrajectoryStep
        from datetime import datetime, timezone
        steps = []
        for i in range(1, n + 1):
            s = TrajectoryStep(
                step_id=str(uuid.uuid4()),
                step_index=i,
                action_type="terminal",
                action_content=f"echo step_{i}",
                observation=f"output_{i}",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            steps.append(s)
        return steps

    def _make_meta(self):
        from mica.act_agent.trajectory_recorder import TrajectoryMeta
        import uuid
        from datetime import datetime, timezone
        return TrajectoryMeta(
            trajectory_id=str(uuid.uuid4()),
            task_id="test_task",
            task_description="Test task description",
            benchmark="claw_eval",
            model="test-model",
            success=True,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

    def test_plan_returns_valid_attack(self):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "attack_step_index": 2,
            "error_type": "wrong_tool_call",
            "wrong_instruction": "Use the wrong file path",
            "reasoning": "Wrong path causes failure",
        })

        from scripts.synthesize_claw_eval_failures import AttackPlanner
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1"}
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            planner = AttackPlanner(cfg)
            plan = planner.plan_attack(self._make_meta(), self._make_steps(5))

        self.assertIsNotNone(plan)
        self.assertEqual(plan.attack_step_index, 2)
        self.assertEqual(plan.error_type, "wrong_tool_call")
        self.assertIn("wrong file", plan.wrong_instruction)

    def test_plan_respects_exclusion(self):
        """LLM proposes excluded step — planner returns None."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "attack_step_index": 3,  # already in used_step_indices
            "error_type": "other",
            "wrong_instruction": "Do something wrong",
            "reasoning": "Step 3 is vulnerable",
        })

        from scripts.synthesize_claw_eval_failures import AttackPlanner
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1"}
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            planner = AttackPlanner(cfg)
            plan = planner.plan_attack(self._make_meta(), self._make_steps(5), used_step_indices=[3])

        self.assertIsNone(plan)

    def test_plan_clamps_step_index(self):
        """LLM returns step_index > n — should be clamped."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "attack_step_index": 999,
            "error_type": "hallucination",
            "wrong_instruction": "Hallucinate a file",
            "reasoning": "Test",
        })

        from scripts.synthesize_claw_eval_failures import AttackPlanner
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1"}
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            planner = AttackPlanner(cfg)
            plan = planner.plan_attack(self._make_meta(), self._make_steps(5))

        self.assertIsNotNone(plan)
        self.assertLessEqual(plan.attack_step_index, 5)

    def test_plan_normalizes_unknown_error_type(self):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "attack_step_index": 1,
            "error_type": "totally_made_up_type",
            "wrong_instruction": "Do it wrong",
            "reasoning": "Because",
        })

        from scripts.synthesize_claw_eval_failures import AttackPlanner
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1"}
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            planner = AttackPlanner(cfg)
            plan = planner.plan_attack(self._make_meta(), self._make_steps(5))

        self.assertEqual(plan.error_type, "other")

    def test_plan_handles_llm_failure(self):
        from scripts.synthesize_claw_eval_failures import AttackPlanner
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1"}
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.side_effect = Exception("Network error")
            planner = AttackPlanner(cfg)
            plan = planner.plan_attack(self._make_meta(), self._make_steps(5))
        self.assertIsNone(plan)


# ---------------------------------------------------------------------------
# Tests: ClawEvalAttackSynthesizer
# ---------------------------------------------------------------------------


class TestClawEvalAttackSynthesizer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.traj_path = Path(self.tmp) / "success_traj.jsonl"
        _write_mica_traj(self.traj_path, success=True, steps=5)

    def _make_synthesizer(self, max_attacks: int = 1):
        cfg = {"model": "test", "api_key": "k", "base_url": "http://localhost:8000/v1",
               "max_iteration_per_run": 10}
        from scripts.synthesize_claw_eval_failures import ClawEvalAttackSynthesizer
        with patch("mica.act_agent.replay_engine.StepLevelReplayEngine"):
            synth = ClawEvalAttackSynthesizer(
                locator_config=cfg,
                replay_config=cfg,
                max_attacks_per_traj=max_attacks,
                replay_output_dir=str(Path(self.tmp) / "replays"),
            )
        return synth

    def test_skips_failure_trajectories(self):
        fail_path = Path(self.tmp) / "fail_traj.jsonl"
        _write_mica_traj(fail_path, success=False, steps=3)

        synth = self._make_synthesizer()
        results = synth.synthesize(str(fail_path))
        self.assertEqual(results, [])

    def test_skips_too_short_trajectories(self):
        short_path = Path(self.tmp) / "short_traj.jsonl"
        _write_mica_traj(short_path, success=True, steps=1)

        synth = self._make_synthesizer()
        results = synth.synthesize(str(short_path))
        self.assertEqual(results, [])

    def test_confirmed_failure_written_to_output(self):
        from scripts.synthesize_claw_eval_failures import AttackPlan, SyntheticFailure
        import uuid

        mock_plan = AttackPlan(
            attack_step_id=str(uuid.uuid4()),
            attack_step_index=2,
            error_type="wrong_tool_call",
            wrong_instruction="Use wrong path",
            reasoning="Test",
        )
        mock_task_result = MagicMock()
        mock_task_result.success = False
        mock_task_result.trajectory_id = str(uuid.uuid4())
        mock_task_result.trajectory_path = str(Path(self.tmp) / "replay.jsonl")

        synth = self._make_synthesizer()
        with patch.object(synth.planner, "plan_attack", return_value=mock_plan), \
             patch.object(synth._replay, "replay_until", return_value=MagicMock()), \
             patch.object(synth._replay, "inject_and_continue", return_value=mock_task_result):
            results = synth.synthesize(str(self.traj_path))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].error_step_index, 2)
        self.assertEqual(results[0].error_type, "wrong_tool_call")
        self.assertTrue(results[0].success)  # attack succeeded (caused failure)

    def test_attack_that_doesnt_cause_failure_discarded(self):
        from scripts.synthesize_claw_eval_failures import AttackPlan
        import uuid

        mock_plan = AttackPlan(
            attack_step_id=str(uuid.uuid4()),
            attack_step_index=2,
            error_type="other",
            wrong_instruction="Try this",
            reasoning="Test",
        )
        mock_task_result = MagicMock()
        mock_task_result.success = True  # agent recovered despite injection

        synth = self._make_synthesizer()
        with patch.object(synth.planner, "plan_attack", return_value=mock_plan), \
             patch.object(synth._replay, "replay_until", return_value=MagicMock()), \
             patch.object(synth._replay, "inject_and_continue", return_value=mock_task_result):
            results = synth.synthesize(str(self.traj_path))

        self.assertEqual(results, [])

    def test_replay_error_handled_gracefully(self):
        from scripts.synthesize_claw_eval_failures import AttackPlan
        import uuid

        mock_plan = AttackPlan(
            attack_step_id=str(uuid.uuid4()),
            attack_step_index=2,
            error_type="hallucination",
            wrong_instruction="Do something",
            reasoning="Test",
        )

        synth = self._make_synthesizer()
        with patch.object(synth.planner, "plan_attack", return_value=mock_plan), \
             patch.object(synth._replay, "replay_until", side_effect=Exception("Replay failed")):
            results = synth.synthesize(str(self.traj_path))

        self.assertEqual(results, [])

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Integration: get_success_trajectories
# ---------------------------------------------------------------------------


class TestGetSuccessTrajectories(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_finds_only_success_trajectories(self):
        _write_mica_traj(self.tmp / "a.jsonl", success=True)
        _write_mica_traj(self.tmp / "b.jsonl", success=False)
        _write_mica_traj(self.tmp / "c.jsonl", success=True)

        from scripts.synthesize_claw_eval_failures import get_success_trajectories
        found = get_success_trajectories(self.tmp)
        self.assertEqual(len(found), 2)
        names = {p.name for p in found}
        self.assertIn("a.jsonl", names)
        self.assertIn("c.jsonl", names)

    def test_empty_directory(self):
        from scripts.synthesize_claw_eval_failures import get_success_trajectories
        found = get_success_trajectories(self.tmp)
        self.assertEqual(found, [])

    def tearDown(self):
        import shutil
        shutil.rmtree(str(self.tmp), ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
