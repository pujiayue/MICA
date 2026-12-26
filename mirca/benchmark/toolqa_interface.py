"""
ToolQA benchmark interface.

ToolQA: A Dataset for LLM Question Answering with External Tools
(Zhuang et al., 2023)  arXiv 2306.13304

用途：补充工具调用密集型失败轨迹，覆盖
tool_planning_inconsistency / cot_unfaithfulness / goal_drift 类错误。
"""
from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, Task, BenchmarkResult


# Tool types available in ToolQA
TOOLQA_TOOL_TYPES = [
    "calculator",      # arithmetic computation
    "table_lookup",    # structured table QA
    "sql_query",       # database query
    "knowledge_graph", # KG traversal
    "code_executor",   # Python code execution
    "search",          # document retrieval
    "calendar",        # date/time reasoning
    "weather",         # weather API
]


class ToolQAInterface(BaseBenchmark):
    """
    Interface for ToolQA benchmark.

    Each task: question requiring one or more tool calls to answer.
    Evaluation: exact match or F1 against gold answer.

    Dataset splits: easy / hard (by required number of tool calls and reasoning depth)
    HuggingFace: Zhuofeng-Li/ToolQA
    GitHub: https://github.com/night-chen/ToolQA

    TODO: Download with `huggingface-cli download Zhuofeng-Li/ToolQA`
    """

    name = "toolqa"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits_toolqa.json",
        difficulty: str = "hard",   # "easy" or "hard"
        tool_types: list[str] | None = None,
        max_tasks: int | None = None,
        hf_cache_dir: str | None = None,
    ):
        super().__init__(data_dir, splits_file)
        self._difficulty = difficulty
        self._tool_types = tool_types  # None = all types
        self._max_tasks = max_tasks
        self._hf_cache_dir = hf_cache_dir
        self._tasks: list[Task] | None = None

    def _load_tasks(self) -> list[Task]:
        if self._tasks is not None:
            return self._tasks

        items = self._load_raw_items()
        tasks = []
        for i, item in enumerate(items):
            # local jsonl files use "tool" field derived from filename; HF version may vary
            tool_type = (item.get("tool_type") or item.get("type")
                         or item.get("tool") or "unknown")
            if self._tool_types and tool_type not in self._tool_types:
                continue

            qid = item.get("qid") or item.get("id") or str(i)
            tasks.append(Task(
                task_id=f"toolqa_{self._difficulty}_{qid}",
                description=item.get("question", ""),
                metadata={
                    "qid": qid,
                    "gold_answer": str(item.get("answer", "")),
                    "tool_type": tool_type,
                    "difficulty": self._difficulty,
                    "required_tools": item.get("required_tools", [tool_type]),
                    "context": item.get("context", ""),
                },
            ))
            if self._max_tasks and len(tasks) >= self._max_tasks:
                break

        self._tasks = tasks
        return tasks

    def _load_raw_items(self) -> list[dict]:
        """Load from local data/toolqa/questions/{difficulty}/ jsonl files (preferred)
        or fall back to HuggingFace Hub."""
        import glob as _glob
        import json as _json
        from pathlib import Path as _Path

        local_dir = self.data_dir / "toolqa" / "questions" / self._difficulty
        if local_dir.exists():
            items: list[dict] = []
            for fpath in sorted(local_dir.glob("*.jsonl")):
                tool_name = fpath.stem.replace(f"-{self._difficulty}", "")
                for line in fpath.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        obj = _json.loads(line)
                        obj.setdefault("tool", tool_name)
                        items.append(obj)
            if items:
                return items

        # Fallback: HuggingFace
        try:
            import os
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from datasets import load_dataset
            ds = load_dataset("Zhuofeng-Li/ToolQA", split=self._difficulty,
                              cache_dir=self._hf_cache_dir)
            return list(ds)
        except Exception as e:
            raise RuntimeError(
                f"ToolQA not found locally at {local_dir} and HF download failed.\n"
                f"Run: cd mirca_project && bash scripts/download_toolqa.sh\n{e}"
            )

    def get_train_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        return all_tasks[:int(len(all_tasks) * 0.8)]

    def get_test_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        return all_tasks[int(len(all_tasks) * 0.8):]

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate by exact match (primary) or token F1 (fallback) against gold answer.
        Extracts the agent's final answer from the last assistant turn in the trajectory.
        """
        gold_answer = task.metadata.get("gold_answer", "")
        predicted_answer = self._extract_final_answer(trajectory_path)

        if not predicted_answer:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no answer extracted from trajectory"},
            )

        exact = self._normalize(predicted_answer) == self._normalize(gold_answer)
        f1 = self._token_f1(predicted_answer, gold_answer)
        success = exact or f1 >= 0.8

        return BenchmarkResult(
            task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
            success=success, total_steps=0,
            metadata={
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "exact_match": exact,
                "f1": round(f1, 3),
            },
        )

    def _extract_final_answer(self, trajectory_path: str) -> str | None:
        """Extract final answer from trajectory: last step with 'Final Answer:' or 'Answer:'."""
        try:
            with open(trajectory_path) as f:
                lines = [json.loads(l) for l in f if l.strip()]
            for step in reversed(lines):
                content = step.get("action_content") or step.get("observation") or ""
                for pattern in [
                    r"(?:Final Answer|Answer)\s*:\s*(.+?)(?:\n|$)",
                    r"The answer is\s*:?\s*(.+?)(?:\n|$)",
                ]:
                    m = re.search(pattern, content, re.IGNORECASE)
                    if m:
                        return m.group(1).strip()
        except Exception:
            pass
        return None

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return " ".join(text.split())

    @staticmethod
    def _token_f1(pred: str, gold: str) -> float:
        pred_tokens = ToolQAInterface._normalize(pred).split()
        gold_tokens = ToolQAInterface._normalize(gold).split()
        if not pred_tokens or not gold_tokens:
            return 0.0
        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)
