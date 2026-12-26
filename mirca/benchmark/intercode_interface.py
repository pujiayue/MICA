"""InterCode-Bash (NL2Bash) benchmark interface.

Tasks: 200 train + 24 test NL-to-Bash tasks from princeton-nlp/intercode.
Each task has a natural-language query and a gold bash command.
Evaluation: run the agent's produced command and compare stdout with gold output,
or fall back to string similarity when execution is unavailable.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task


class InterCodeBash(BaseBenchmark):
    """InterCode NL2Bash benchmark."""

    name = "intercode_bash"

    def __init__(
        self,
        data_dir: str = "data/intercode",
        splits_file: str = "data/multi_splits.json",
        execution_timeout: int = 10,
    ):
        super().__init__(data_dir=data_dir, splits_file=splits_file)
        self.execution_timeout = execution_timeout
        self._train: list[Task] | None = None
        self._test: list[Task] | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_split(self, split: str) -> list[Task]:
        filename = f"nl2bash_{split}.json"
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"InterCode data not found at {path}. "
                "Run scripts/download_benchmark_data.py first."
            )
        with open(path) as f:
            raw = json.load(f)
        return [self._parse_task(item) for item in raw]

    @staticmethod
    def _parse_task(item: dict[str, Any]) -> Task:
        task_id = item.get("task_id", "ic_bash_unknown")
        query = item.get("query", "")
        gold = item.get("gold", "")

        description = (
            "You are a bash expert. Your task is to write a single bash command "
            "that fulfills the following request. Output ONLY the bash command, "
            "no explanation.\n\n"
            f"Request: {query}"
        )

        return Task(
            task_id=task_id,
            description=description,
            metadata={
                "query": query,
                "gold": gold,
                "split": item.get("split", "unknown"),
                "benchmark": "intercode_bash",
            },
        )

    # ------------------------------------------------------------------
    # BaseBenchmark interface
    # ------------------------------------------------------------------

    def get_train_tasks(self) -> list[Task]:
        if self._train is None:
            self._train = self._load_split("train")
        return self._train

    def get_test_tasks(self) -> list[Task]:
        if self._test is None:
            self._test = self._load_split("test")
        return self._test

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate the trajectory.

        Strategy:
        1. Extract the last bash command from the trajectory (action_type=run or bash).
        2. Execute both gold and agent commands in a temp dir and compare stdout.
        3. If execution fails, fall back to token-level F1 similarity ≥ 0.7.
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

        agent_cmd = self._extract_bash_command(steps)
        gold_cmd = task.metadata.get("gold", "")

        if not agent_cmd:
            return BenchmarkResult(
                task_id=task.task_id,
                trajectory_id=traj_id,
                trajectory_path=trajectory_path,
                success=False,
                total_steps=len(steps),
                metadata={"error": "no bash command found in trajectory", "gold": gold_cmd},
            )

        # Try execution-based comparison first
        success, eval_method = self._compare_by_execution(agent_cmd, gold_cmd)
        if eval_method == "fallback":
            success = self._token_f1(agent_cmd, gold_cmd) >= 0.7
            eval_method = "token_f1"

        return BenchmarkResult(
            task_id=task.task_id,
            trajectory_id=traj_id,
            trajectory_path=trajectory_path,
            success=success,
            total_steps=len(steps),
            metadata={
                "agent_cmd": agent_cmd,
                "gold_cmd": gold_cmd,
                "eval_method": eval_method,
                "benchmark": self.name,
            },
        )

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_bash_command(steps: list[dict]) -> str:
        """Extract the last terminal/run action content from the trajectory."""
        bash_types = {"run", "bash", "execute", "terminal", "cmd"}
        for step in reversed(steps):
            atype = step.get("action_type", "").lower()
            if any(bt in atype for bt in bash_types):
                return step.get("action_content", "").strip()
        # Fall back to last non-empty action
        for step in reversed(steps):
            content = step.get("action_content", "").strip()
            if content:
                return content
        return ""

    def _compare_by_execution(self, agent_cmd: str, gold_cmd: str) -> tuple[bool, str]:
        """
        Run both commands in a temp directory and compare stdout.
        Returns (success, method_used).
        """
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                gold_out = self._run_cmd(gold_cmd, tmpdir)
                agent_out = self._run_cmd(agent_cmd, tmpdir)
            if gold_out is None or agent_out is None:
                return False, "fallback"
            return gold_out.strip() == agent_out.strip(), "execution"
        except Exception:
            return False, "fallback"

    def _run_cmd(self, cmd: str, cwd: str) -> str | None:
        """Run a shell command and return stdout, or None on error."""
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=self.execution_timeout,
            )
            return result.stdout
        except Exception:
            return None

    @staticmethod
    def _token_f1(pred: str, gold: str) -> float:
        """Token-level F1 between predicted and gold command strings."""
        pred_toks = set(pred.split())
        gold_toks = set(gold.split())
        if not gold_toks:
            return 1.0 if not pred_toks else 0.0
        tp = len(pred_toks & gold_toks)
        if tp == 0:
            return 0.0
        precision = tp / len(pred_toks) if pred_toks else 0.0
        recall = tp / len(gold_toks)
        return 2 * precision * recall / (precision + recall)
