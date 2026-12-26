"""
KodCode benchmark interface.

KodCode-V1: Large-scale Python programming dataset with problems, solutions, and test cases.
HuggingFace: KodCode-AI/KodCode-V1

用途：补充 SWE-bench-lite 缺少的算法/函数级失败轨迹，覆盖
overconfident_hallucination / knowledge_boundary_exceeded / shortcut_reasoning 类错误。
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, Task, BenchmarkResult


class KodCodeInterface(BaseBenchmark):
    """
    Interface for KodCode-V1 benchmark.

    Each task: Python programming problem with test cases.
    Evaluation: run pytest on generated solution; all tests pass = success.

    Dataset fields (from HF):
        - question_id: str
        - question: str   (problem description)
        - solutions: list[str]  (reference solutions)
        - test_cases: str  (pytest-compatible test code)
        - difficulty: str  (easy/medium/hard)
        - subset: str  (algorithm/data_structure/system etc.)

    TODO: Download dataset with `huggingface-cli download KodCode-AI/KodCode-V1`
    """

    name = "kodcode"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits_kodcode.json",
        hf_cache_dir: str = None,
        difficulty_filter: list[str] | None = None,
        max_tasks: int | None = None,
    ):
        super().__init__(data_dir, splits_file)
        self._hf_cache_dir = hf_cache_dir
        self._difficulty_filter = difficulty_filter or ["medium", "hard"]
        self._max_tasks = max_tasks
        self._tasks: list[Task] | None = None

    def _load_tasks(self) -> list[Task]:
        if self._tasks is not None:
            return self._tasks

        try:
            import os
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from datasets import load_dataset
            ds = load_dataset(
                "KodCode/KodCode-V1",
                split="train",
                cache_dir=self._hf_cache_dir,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load KodCode dataset. "
                f"Run: HF_ENDPOINT=https://hf-mirror.com huggingface-cli download KodCode/KodCode-V1\n{e}"
            )

        tasks = []
        for item in ds:
            difficulty = item.get("gpt_difficulty") or item.get("difficulty") or ""
            if self._difficulty_filter and difficulty not in self._difficulty_filter:
                continue
            tasks.append(Task(
                task_id=f"kodcode_{item['question_id']}",
                description=item["question"],
                metadata={
                    "question_id": item["question_id"],
                    "test_cases": item.get("test", item.get("test_cases", "")),
                    "difficulty": difficulty,
                    "subset": item.get("subset", ""),
                    "reference_solution": item.get("solution", (item.get("solutions") or [""])[0]),
                },
            ))
            if self._max_tasks and len(tasks) >= self._max_tasks:
                break

        self._tasks = tasks
        return tasks

    def get_train_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        train_cutoff = int(len(all_tasks) * 0.8)
        return all_tasks[:train_cutoff]

    def get_test_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        train_cutoff = int(len(all_tasks) * 0.8)
        return all_tasks[train_cutoff:]

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate by running the test cases against the agent-generated solution.
        Looks for the agent's output file in a standard location relative to trajectory.
        """
        test_code = task.metadata.get("test_cases", "")
        if not test_code:
            return BenchmarkResult(
                task_id=task.task_id,
                trajectory_id="",
                trajectory_path=trajectory_path,
                success=False,
                total_steps=0,
                metadata={"error": "no test cases"},
            )

        # Find agent-generated solution file (convention: same dir as trajectory, .py extension)
        traj_path = Path(trajectory_path)
        solution_candidates = list(traj_path.parent.glob("solution*.py")) + \
                              list(traj_path.parent.glob("answer*.py"))
        if not solution_candidates:
            return BenchmarkResult(
                task_id=task.task_id,
                trajectory_id="",
                trajectory_path=trajectory_path,
                success=False,
                total_steps=0,
                metadata={"error": "no solution file found"},
            )

        solution_code = solution_candidates[0].read_text()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "solution.py").write_text(solution_code)
            (tmp / "test_solution.py").write_text(
                "from solution import *\n\n" + test_code
            )
            result = subprocess.run(
                ["python", "-m", "pytest", "test_solution.py", "-x", "-q", "--tb=short"],
                capture_output=True, text=True, timeout=30, cwd=tmpdir,
            )
            success = result.returncode == 0

        return BenchmarkResult(
            task_id=task.task_id,
            trajectory_id="",
            trajectory_path=trajectory_path,
            success=success,
            total_steps=0,
            metadata={
                "pytest_stdout": result.stdout[-500:],
                "pytest_returncode": result.returncode,
            },
        )
