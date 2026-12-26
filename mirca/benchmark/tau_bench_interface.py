"""τ-bench benchmark interface (airline domain).

Tasks: 50 airline tool-calling tasks from sierra-research/tau-bench.
Each task has a natural-language instruction and a ground-truth action sequence.
Evaluation: check whether the trajectory's tool calls match the expected actions.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task


class TauBenchAirline(BaseBenchmark):
    """τ-bench airline-domain benchmark."""

    name = "tau_bench_airline"

    def __init__(
        self,
        data_dir: str = "data/tau_bench",
        splits_file: str = "data/multi_splits.json",
        train_ratio: float = 0.8,
        seed: int = 42,
    ):
        super().__init__(data_dir=data_dir, splits_file=splits_file)
        self.train_ratio = train_ratio
        self.seed = seed
        self._tasks: list[Task] | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_all_tasks(self) -> list[Task]:
        if self._tasks is not None:
            return self._tasks

        tasks_file = self.data_dir / "airline_tasks.json"
        if not tasks_file.exists():
            raise FileNotFoundError(
                f"τ-bench airline data not found at {tasks_file}. "
                "Run scripts/download_benchmark_data.py first."
            )

        with open(tasks_file) as f:
            raw = json.load(f)

        self._tasks = [self._parse_task(item) for item in raw]
        return self._tasks

    @staticmethod
    def _parse_task(item: dict[str, Any]) -> Task:
        task_id = item.get("task_id", f"tau_airline_{item.get('annotator', 0):03d}")
        instruction = item.get("instruction", "")
        user_id = item.get("user_id", "")

        # Build a richer description for the Act Agent
        description = (
            f"You are a helpful airline agent.\n"
            f"User ID: {user_id}\n\n"
            f"Task: {instruction}"
        )

        return Task(
            task_id=task_id,
            description=description,
            metadata={
                "annotator": item.get("annotator"),
                "user_id": user_id,
                "instruction": instruction,
                "actions": item.get("actions", []),
                "domain": item.get("domain", "airline"),
                "benchmark": "tau_bench_airline",
            },
        )

    def _get_split_ids(self) -> tuple[list[str], list[str]]:
        """Return (train_ids, test_ids) using saved splits or generate fresh ones."""
        if self.splits_file.exists():
            with open(self.splits_file) as f:
                multi = json.load(f)
            bench = multi.get(self.name, {})
            if bench.get("train") and bench.get("test"):
                return bench["train"], bench["test"]

        # Generate splits deterministically
        tasks = self._load_all_tasks()
        ids = [t.task_id for t in tasks]
        rng = random.Random(self.seed)
        shuffled = ids[:]
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * self.train_ratio)
        return shuffled[:cut], shuffled[cut:]

    # ------------------------------------------------------------------
    # BaseBenchmark interface
    # ------------------------------------------------------------------

    def get_train_tasks(self) -> list[Task]:
        all_tasks = self._load_all_tasks()
        train_ids, _ = self._get_split_ids()
        id_set = set(train_ids)
        return [t for t in all_tasks if t.task_id in id_set]

    def get_test_tasks(self) -> list[Task]:
        all_tasks = self._load_all_tasks()
        _, test_ids = self._get_split_ids()
        id_set = set(test_ids)
        return [t for t in all_tasks if t.task_id in id_set]

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate by comparing trajectory tool calls with ground-truth actions.

        Metric: action-sequence exact match (all expected tool names appear
        in order in the trajectory's action_type fields).
        """
        traj_file = Path(trajectory_path)
        if not traj_file.exists():
            return BenchmarkResult(
                task_id=task.task_id,
                trajectory_id="",
                trajectory_path=trajectory_path,
                success=False,
                total_steps=0,
                metadata={"error": "trajectory file not found"},
            )

        steps = []
        traj_id = ""
        with open(traj_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("type") == "meta":
                    traj_id = record.get("trajectory_id", "")
                elif record.get("type") == "step":
                    steps.append(record)

        expected_actions: list[dict] = task.metadata.get("actions", [])
        tool_names_in_traj = [s.get("action_type", "") for s in steps]

        success = self._check_action_match(expected_actions, tool_names_in_traj)

        return BenchmarkResult(
            task_id=task.task_id,
            trajectory_id=traj_id,
            trajectory_path=trajectory_path,
            success=success,
            total_steps=len(steps),
            metadata={
                "expected_actions": [a["name"] for a in expected_actions],
                "actual_action_types": tool_names_in_traj,
                "benchmark": self.name,
            },
        )

    @staticmethod
    def _check_action_match(
        expected: list[dict], actual_types: list[str]
    ) -> bool:
        """
        Subsequence check: all expected tool names must appear (in order)
        among actual action types.
        """
        if not expected:
            return True
        exp_names = [a["name"] for a in expected]
        it = iter(actual_types)
        return all(any(name in tok for tok in it) for name in exp_names)
