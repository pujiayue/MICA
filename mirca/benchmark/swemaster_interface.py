"""
SWE-Master benchmark interface.

RUC AI Box (赵鑫 lab) SWE-Master post-training pipeline integrates four datasets:
  SWE-Gym / SWE-rebench / R2E-Gym / SWE-smith

All are SWE-bench-format tasks (instance_id + problem_statement + FAIL_TO_PASS tests).
This interface loads any subset of them and exposes them as MIRCA Task objects.

HuggingFace IDs:
  SWE-Gym:    SWE-Gym/SWE-Gym
  SWE-rebench: RUCAIBox/SWE-rebench  (or princeton-nlp/SWE-bench_Verified)
  R2E-Gym:    r2e-project/R2E-Gym
  SWE-smith:  SWE-bench/SWEsmith

Paper: https://arxiv.org/abs/2602.03411
GitHub: https://github.com/RUCAIBox/SWE-Master
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

os.environ.pop("all_proxy", None)
os.environ.pop("ALL_PROXY", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task
from mirca.utils.logging import get_logger

logger = get_logger("mirca.benchmark.swemaster")

# Sub-datasets bundled in SWE-Master, with their HuggingFace IDs and splits
SWEMASTER_SOURCES: dict[str, dict] = {
    "swe_gym": {
        "repo_id": "SWE-Gym/SWE-Gym",
        "split": "train",        # 2438 rows
        "size": 2438,
    },
    "swe_rebench": {
        "repo_id": "nebius/SWE-rebench",
        "split": "filtered",     # splits: test / filtered; use filtered (6542 curated rows)
        "size": 6542,
    },
    "r2e_gym": {
        "repo_id": "R2E-Gym/R2E-Gym-V1",
        "split": "train",        # 8101 rows
        "size": 8101,
    },
    "swe_smith": {
        "repo_id": "SWE-bench/SWE-smith",
        "split": "train",        # 59136 rows
        "size": 59136,
    },
}


class SWEMasterInterface(BaseBenchmark):
    """
    Interface for SWE-Master source datasets (SWE-bench format).

    Loads one or more of the four sub-datasets.  Each task is a GitHub issue
    to be resolved via code patch; evaluation reuses the SWE-bench FAIL_TO_PASS
    harness (requires Docker + swebench package).

    No overlap with SWE-bench-Lite (300 instances) by design — SWE-Master
    sources target different repos or additional instances.
    """

    name = "swemaster"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits_swemaster.json",
        sources: list[str] | None = None,
        max_tasks: int | None = None,
        hf_cache_dir: str | None = None,
        train_ratio: float = 0.8,
    ):
        super().__init__(data_dir, splits_file)
        # Default: load the two smallest sources first (faster iteration)
        self._sources = sources or ["swe_gym", "r2e_gym"]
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

        tasks: list[Task] = []
        for source_name in self._sources:
            if source_name not in SWEMASTER_SOURCES:
                logger.warning("Unknown SWE-Master source: %s — skipping", source_name)
                continue
            source_cfg = SWEMASTER_SOURCES[source_name]
            try:
                batch = self._load_source(source_name, source_cfg)
                tasks.extend(batch)
                logger.info("SWE-Master [%s]: %d tasks loaded", source_name, len(batch))
            except Exception as e:
                logger.error("Failed to load %s: %s", source_name, e)

            if self._max_tasks and len(tasks) >= self._max_tasks:
                break

        if self._max_tasks:
            tasks = tasks[: self._max_tasks]

        # Remove any instance_ids that overlap with SWE-bench-Lite
        swebench_lite_ids = self._load_swebench_lite_ids()
        before = len(tasks)
        tasks = [t for t in tasks if t.task_id not in swebench_lite_ids]
        logger.info(
            "SWE-Master: %d tasks after dedup (removed %d SWE-bench-Lite overlaps)",
            len(tasks), before - len(tasks),
        )

        self._tasks = tasks
        return tasks

    def _load_source(self, name: str, cfg: dict) -> list[Task]:
        from datasets import load_dataset

        ds = load_dataset(
            cfg["repo_id"],
            split=cfg["split"],
            cache_dir=self._hf_cache_dir,
            trust_remote_code=True,
        )
        tasks = []
        for item in ds:
            # Normalize fields across dataset variants
            # R2E-Gym uses repo_name/commit_hash; others use repo/base_commit
            instance_id = (
                item.get("instance_id")
                or item.get("id")
                or item.get("task_id")
                # R2E-Gym: synthesize id from repo_name + commit_hash prefix
                or (f"{item['repo_name']}_{item['commit_hash'][:8]}"
                    if item.get("repo_name") and item.get("commit_hash") else "")
                or ""
            )
            if not instance_id:
                continue
            repo = item.get("repo") or item.get("repo_name") or ""
            base_commit = item.get("base_commit") or item.get("commit_hash") or ""
            fail_to_pass = item.get("FAIL_TO_PASS") or item.get("fail_to_pass") or []
            pass_to_pass = item.get("PASS_TO_PASS") or item.get("pass_to_pass") or []
            description = (
                item.get("problem_statement")
                or item.get("description")
                or item.get("prompt")
                or ""
            )
            tasks.append(Task(
                task_id=f"swemaster_{name}_{instance_id}",
                description=description,
                metadata={
                    "instance_id": instance_id,
                    "repo": repo,
                    "base_commit": base_commit,
                    "fail_to_pass": fail_to_pass,
                    "pass_to_pass": pass_to_pass,
                    "source": name,
                    "difficulty": item.get("difficulty", ""),
                    "docker_image": item.get("docker_image") or item.get("image_name") or "",
                },
            ))
        return tasks

    def _load_swebench_lite_ids(self) -> set[str]:
        cache = self.data_dir / "swebench_lite_tasks.json"
        if not cache.exists():
            return set()
        try:
            with open(cache) as f:
                items = json.load(f)
            return {item.get("instance_id", "") for item in items}
        except Exception:
            return set()

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def get_train_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        cutoff = int(len(all_tasks) * self._train_ratio)
        return all_tasks[:cutoff]

    def get_test_tasks(self) -> list[Task]:
        all_tasks = self._load_tasks()
        cutoff = int(len(all_tasks) * self._train_ratio)
        return all_tasks[cutoff:]

    # ------------------------------------------------------------------
    # Evaluation (SWE-bench harness)
    # ------------------------------------------------------------------

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """
        Evaluate by applying the agent's patch and running FAIL_TO_PASS tests
        via the official SWE-bench Docker harness.

        Requires: `pip install swebench` and Docker daemon.
        """
        traj_path = Path(trajectory_path)

        # Extract patch from trajectory metadata
        patch = self._extract_patch(traj_path)
        if not patch:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no patch extracted from trajectory"},
            )

        try:
            from swebench.harness.run_evaluation import run_instances
            instance_id = task.metadata["instance_id"]
            result = run_instances(
                predictions={instance_id: {"model_patch": patch}},
                instances=[{"instance_id": instance_id, **task.metadata}],
            )
            success = result.get(instance_id, {}).get("resolved", False)
        except Exception as e:
            logger.warning("SWE harness failed for %s: %s", task.task_id, e)
            success = False

        return BenchmarkResult(
            task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
            success=success, total_steps=0,
            metadata={"patch_length": len(patch)},
        )

    def _extract_patch(self, traj_path: Path) -> str:
        """Extract final_patch from last trajectory step that has it."""
        try:
            with open(traj_path) as f:
                steps = [json.loads(line) for line in f if line.strip()]
            for step in reversed(steps):
                patch = step.get("final_patch") or step.get("patch") or ""
                if patch:
                    return patch
        except Exception:
            pass
        return ""
