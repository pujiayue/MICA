"""Abstract benchmark interface."""

import abc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Task:
    task_id: str
    description: str
    metadata: dict[str, Any]


@dataclass
class BenchmarkResult:
    task_id: str
    trajectory_id: str
    trajectory_path: str
    success: bool
    total_steps: int
    metadata: dict[str, Any]


class BaseBenchmark(abc.ABC):
    """Abstract interface for all benchmarks."""

    name: str = ""

    def __init__(self, data_dir: str = "data", splits_file: str = "data/splits.json"):
        self.data_dir = Path(data_dir)
        self.splits_file = Path(splits_file)

    @abc.abstractmethod
    def get_train_tasks(self) -> list[Task]:
        """Return tasks for the training split."""
        ...

    @abc.abstractmethod
    def get_test_tasks(self) -> list[Task]:
        """Return tasks for the test split."""
        ...

    @abc.abstractmethod
    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """Evaluate a completed trajectory against the task's success criteria."""
        ...

    def save_splits(self, train_ids: list[str], test_ids: list[str]) -> None:
        self.splits_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.splits_file, "w") as f:
            json.dump({"train": train_ids, "test": test_ids}, f, indent=2)

    def load_splits(self) -> tuple[list[str], list[str]]:
        with open(self.splits_file) as f:
            data = json.load(f)
        return data["train"], data["test"]
