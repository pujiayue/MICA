"""
BIRD benchmark interface.

BIRD: A BIg Bench for Large-Scale Database Grounded Text-to-SQL Reasoning
(Li et al., 2023)  https://bird-bench.github.io/

用途：补充 Text-to-SQL 场景的失败轨迹，覆盖
context_ignorance / knowledge_boundary_exceeded / tool_planning_inconsistency 类错误。
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, Task, BenchmarkResult


class BIRDInterface(BaseBenchmark):
    """
    Interface for BIRD benchmark (Text-to-SQL).

    Each task: natural language question + database → SQL query.
    Evaluation: execution accuracy — agent-generated SQL result set matches gold SQL result set.

    Dataset structure (official BIRD download):
        bird/
          train/
            train.json       [{question_id, db_id, question, SQL, evidence, ...}]
            train_databases/ {db_id}/*.sqlite
          dev/
            dev.json
            dev_databases/

    TODO: Download from https://bird-bench.github.io/ and extract to data/bird/
    """

    name = "bird"

    def __init__(
        self,
        data_dir: str = "data",
        bird_root: str = "data/bird",
        splits_file: str = "data/splits_bird.json",
        max_tasks: int | None = None,
    ):
        super().__init__(data_dir, splits_file)
        self._bird_root = Path(bird_root)
        self._max_tasks = max_tasks

    def _load_split(self, split: str) -> list[Task]:
        split_file = self._bird_root / split / f"{split}.json"
        db_dir = self._bird_root / split / f"{split}_databases"

        if not split_file.exists():
            raise FileNotFoundError(
                f"BIRD {split} data not found at {split_file}. "
                f"Download from https://bird-bench.github.io/ and extract to {self._bird_root}"
            )

        with open(split_file, encoding="utf-8") as f:
            items = json.load(f)

        tasks = []
        for item in items[:self._max_tasks] if self._max_tasks else items:
            db_path = db_dir / item["db_id"] / f"{item['db_id']}.sqlite"
            tasks.append(Task(
                task_id=f"bird_{item['question_id']}",
                description=(
                    f"Database: {item['db_id']}\n"
                    f"Question: {item['question']}\n"
                    f"Evidence: {item.get('evidence', '')}"
                ),
                metadata={
                    "question_id": item["question_id"],
                    "db_id": item["db_id"],
                    "db_path": str(db_path),
                    "gold_sql": item.get("SQL", ""),
                    "difficulty": item.get("difficulty", ""),
                    "evidence": item.get("evidence", ""),
                },
            ))
        return tasks

    def get_train_tasks(self) -> list[Task]:
        return self._load_split("train")

    def get_test_tasks(self) -> list[Task]:
        return self._load_split("dev")

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Execution accuracy: does agent-generated SQL return the same result as gold SQL?
        Looks for agent's SQL output in the trajectory JSONL (last assistant message with SQL).
        """
        db_path = task.metadata.get("db_path", "")
        gold_sql = task.metadata.get("gold_sql", "")

        if not db_path or not gold_sql or not Path(db_path).exists():
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "missing db_path or gold_sql"},
            )

        # Extract predicted SQL from trajectory's last step observation or action
        predicted_sql = self._extract_sql_from_trajectory(trajectory_path)
        if not predicted_sql:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no SQL found in trajectory"},
            )

        success = self._execution_accuracy(db_path, predicted_sql, gold_sql)
        return BenchmarkResult(
            task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
            success=success, total_steps=0,
            metadata={"predicted_sql": predicted_sql, "gold_sql": gold_sql},
        )

    def _extract_sql_from_trajectory(self, trajectory_path: str) -> str | None:
        """Extract the last SQL query from trajectory JSONL."""
        import re
        try:
            with open(trajectory_path) as f:
                lines = [json.loads(l) for l in f if l.strip()]
            for step in reversed(lines):
                content = step.get("action_content") or step.get("observation") or ""
                # Find SELECT ... FROM ... patterns
                m = re.search(
                    r"(SELECT\s+[\s\S]+?(?:;|$))",
                    content, re.IGNORECASE | re.MULTILINE,
                )
                if m:
                    return m.group(1).strip().rstrip(";")
        except Exception:
            pass
        return None

    def _execution_accuracy(self, db_path: str, predicted_sql: str, gold_sql: str) -> bool:
        """Compare execution results of predicted vs gold SQL."""
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(gold_sql)
            gold_rows = set(tuple(row) for row in cur.fetchall())
            cur.execute(predicted_sql)
            pred_rows = set(tuple(row) for row in cur.fetchall())
            conn.close()
            return gold_rows == pred_rows
        except Exception:
            return False
