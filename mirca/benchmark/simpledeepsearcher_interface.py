"""
SimpleDeepSearcher benchmark interface.

RUC AI Box (赵鑫 lab) — 871 high-quality web search reasoning trajectories.
Tasks require multi-hop information retrieval and reasoning.

HuggingFace: RUC-AIBOX/0.8k-data-SimpleDeepSearcher
Paper: https://arxiv.org/abs/2505.16834
GitHub: https://github.com/RUCAIBox/SimpleDeepSearcher

用途：为 MIRCA 补充 web 搜索/推理类多步失败轨迹，覆盖
tool_planning_inconsistency / goal_drift / cot_unfaithfulness 错误类型。

评估方式：Exact Match + Token F1 对比 gold answer（与 ToolQA 相同策略）。
"""
from __future__ import annotations

import json
import os
import re
import string
from pathlib import Path
from typing import Any

os.environ.pop("all_proxy", None)
os.environ.pop("ALL_PROXY", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task
from mirca.utils.logging import get_logger

logger = get_logger("mirca.benchmark.simpledeepsearcher")

HF_DATASET_ID = "RUC-AIBOX/0.8k-data-SimpleDeepSearcher"

# Benchmarks SimpleDeepSearcher is evaluated on (for reference)
SDS_EVAL_BENCHMARKS = ["2WikiMultiHopQA", "MuSiQue", "Bamboogle", "FRAMES", "GAIA"]


class SimpleDeepSearcherInterface(BaseBenchmark):
    """
    Interface for SimpleDeepSearcher dataset.

    Each task: a multi-hop question requiring ≥1 web search calls to answer.
    The dataset provides reference trajectories (output_text) with reasoning
    chains and search interactions — useful both as task source and as
    demonstration data for Act Agent.

    Dataset fields:
        id          int     unique identifier
        question    str     question text
        answer      str     gold answer
        input       str     full system prompt + question
        min_search  int     minimum searches required (0-4)
        output      list    trajectory steps (search queries + results + reasoning)
        output_text str     full trajectory text (1k-14k chars)
        metric      dict    {acc, em, f1, is_valid_answer, math_equal}
    """

    name = "simpledeepsearcher"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits_simpledeepsearcher.json",
        min_search_filter: int | None = None,
        max_tasks: int | None = None,
        hf_cache_dir: str | None = None,
        train_ratio: float = 0.8,
    ):
        super().__init__(data_dir, splits_file)
        self._min_search_filter = min_search_filter
        self._max_tasks = max_tasks
        self._hf_cache_dir = hf_cache_dir
        self._train_ratio = train_ratio
        self._tasks: list[Task] | None = None

    # ------------------------------------------------------------------
    # Task loading
    # ------------------------------------------------------------------

    def _load_tasks(self) -> list[Task]:
        if self._tasks is not None:
            return self._tasks

        items = self._load_raw_items()
        tasks = []
        for item in items:
            min_search = item.get("min_search", 0)
            if self._min_search_filter is not None and min_search < self._min_search_filter:
                continue

            qid = str(item.get("id", len(tasks)))
            tasks.append(Task(
                task_id=f"sds_{qid}",
                description=item.get("question", ""),
                metadata={
                    "qid": qid,
                    "gold_answer": str(item.get("answer", "")),
                    "min_search": min_search,
                    "input_prompt": item.get("input", ""),
                    "reference_trajectory": item.get("output_text", ""),
                    "reference_steps": item.get("output", []),
                    "metric": item.get("metric", {}),
                },
            ))
            if self._max_tasks and len(tasks) >= self._max_tasks:
                break

        self._tasks = tasks
        logger.info("SimpleDeepSearcher: %d tasks loaded", len(tasks))
        return tasks

    def _load_raw_items(self) -> list[dict]:
        """Load from local cache first, then HF hub snapshot, then HuggingFace."""
        # 1. Explicit local copy
        local_path = self.data_dir / "simpledeepsearcher" / "training_data_871.json"
        if local_path.exists():
            with open(local_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else data.get("data", [])

        # 2. HF hub snapshot cache (snapshot_download stores the JSON here)
        hf_home = Path(
            self._hf_cache_dir
            or os.environ.get("HF_HOME", "")
            or Path.home() / ".cache" / "huggingface" / "hub"
        )
        # Handle both HF_HOME and explicit hub sub-dir
        hub_root = hf_home if hf_home.name == "hub" else hf_home / "hub"
        snapshot_glob = list(
            hub_root.glob("datasets--RUC-AIBOX--0.8k-data-SimpleDeepSearcher/snapshots/*/0.8k_train_data.json")
        )
        if snapshot_glob:
            with open(snapshot_glob[0], encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else data.get("data", [])

        # 3. HuggingFace API fallback
        try:
            from datasets import load_dataset, get_dataset_split_names
            splits = get_dataset_split_names(HF_DATASET_ID)
            split = "train" if "train" in splits else splits[0]
            ds = load_dataset(HF_DATASET_ID, split=split, cache_dir=str(hf_home))
            return list(ds)
        except Exception as e:
            raise RuntimeError(
                f"SimpleDeepSearcher not found locally at {local_path} and HF failed.\n"
                f"Run: HF_ENDPOINT=https://hf-mirror.com "
                f"uv run python scripts/download_rucaibox_datasets.py --datasets sds\n{e}"
            )

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def get_train_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        return all_tasks[: int(len(all_tasks) * self._train_ratio)]

    def get_test_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        return all_tasks[int(len(all_tasks) * self._train_ratio) :]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate by EM + token F1 against gold answer.
        Extracts agent's final answer from the last trajectory step with
        'Final Answer:', 'Answer:', or 'The answer is' pattern.
        """
        gold = task.metadata.get("gold_answer", "")
        predicted = self._extract_final_answer(trajectory_path)

        if not predicted:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no answer extracted from trajectory"},
            )

        exact = self._normalize(predicted) == self._normalize(gold)
        f1 = self._token_f1(predicted, gold)
        success = exact or f1 >= 0.8

        return BenchmarkResult(
            task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
            success=success, total_steps=0,
            metadata={
                "predicted_answer": predicted,
                "gold_answer": gold,
                "exact_match": exact,
                "f1": round(f1, 3),
            },
        )

    def _extract_final_answer(self, trajectory_path: str) -> str | None:
        try:
            with open(trajectory_path) as f:
                steps = [json.loads(line) for line in f if line.strip()]
            for step in reversed(steps):
                content = step.get("action_content") or step.get("observation") or ""
                for pattern in [
                    r"(?:Final Answer|Answer)\s*:\s*(.+?)(?:\n|$)",
                    r"The answer is\s*:?\s*(.+?)(?:\n|$)",
                    r"\*\*Answer\*\*\s*:\s*(.+?)(?:\n|$)",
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
        pred_tokens = SimpleDeepSearcherInterface._normalize(pred).split()
        gold_tokens = SimpleDeepSearcherInterface._normalize(gold).split()
        if not pred_tokens or not gold_tokens:
            return 0.0
        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)

    # ------------------------------------------------------------------
    # Helper: export reference trajectories as demonstration data
    # ------------------------------------------------------------------

    def export_reference_trajectories(self, output_dir: str) -> int:
        """
        Export the dataset's reference trajectories to JSONL files.
        These can be used as demonstration data for Act Agent or Critical Agent.
        Returns number of files written.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tasks = self._load_tasks()
        count = 0
        for task in tasks:
            ref = task.metadata.get("reference_trajectory", "")
            if not ref:
                continue
            fpath = out / f"{task.task_id}.txt"
            fpath.write_text(ref, encoding="utf-8")
            count += 1
        logger.info("Exported %d reference trajectories to %s", count, out)
        return count
