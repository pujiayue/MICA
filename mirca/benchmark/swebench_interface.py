"""SWE-Bench-Lite benchmark interface."""

import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

# swebench uses httpx; SOCKS proxy (all_proxy) requires socksio which is not installed — remove it.
# HTTP proxy is kept so HuggingFace downloads can proceed if needed.
for _pvar in ("all_proxy", "ALL_PROXY"):
    os.environ.pop(_pvar, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task
from mirca.utils.logging import get_logger

logger = get_logger("mirca.benchmark.swebench")

DEFAULT_TRAIN_SIZE = 200
DEFAULT_TEST_SIZE = 100
DEFAULT_SEED = 42


class SWEBenchLite(BaseBenchmark):
    """
    SWE-Bench-Lite benchmark interface.

    Task loading:
      - First load attempt: HuggingFace via `swebench` package
      - Cached locally at data/swebench_lite_tasks.json on first load
      - Subsequent runs read from cache

    Train/test split:
      - 200 train / 100 test, random seed 42
      - Persisted in data/splits.json (generated once, reused)

    Evaluation (requires Docker + swebench package):
      1. Extract the git patch from trajectory metadata (final_patch field)
      2. Apply patch to the task's Docker image via swebench harness
      3. Run FAIL_TO_PASS tests; success = all tests pass
    """

    name = "swebench_lite"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits.json",
        train_size: int = DEFAULT_TRAIN_SIZE,
        test_size: int = DEFAULT_TEST_SIZE,
        random_seed: int = DEFAULT_SEED,
    ):
        super().__init__(data_dir, splits_file)
        self.train_size = train_size
        self.test_size = test_size
        self.random_seed = random_seed
        self._all_tasks: list[Task] | None = None
        self._train_ids: list[str] | None = None
        self._test_ids: list[str] | None = None

    # ------------------------------------------------------------------
    # Task loading
    # ------------------------------------------------------------------

    def _load_tasks(self) -> list[Task]:
        if self._all_tasks is not None:
            return self._all_tasks

        cache_file = self.data_dir / "swebench_lite_tasks.json"
        if cache_file.exists():
            with open(cache_file) as f:
                raw = json.load(f)
            self._all_tasks = [
                Task(
                    task_id=d["instance_id"],
                    description=self._format_description(d),
                    metadata=d,
                )
                for d in raw
            ]
            logger.info("Loaded %d tasks from cache %s", len(self._all_tasks), cache_file)
            return self._all_tasks

        try:
            from swebench.harness.utils import load_swebench_dataset
            dataset = load_swebench_dataset("lite", split="test")
            self._all_tasks = [
                Task(
                    task_id=item["instance_id"],
                    description=self._format_description(item),
                    metadata=item,
                )
                for item in dataset
            ]
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w") as f:
                json.dump([t.metadata for t in self._all_tasks], f, indent=2)
            logger.info("Downloaded and cached %d SWE-Bench-Lite tasks", len(self._all_tasks))
        except ImportError:
            logger.warning(
                "swebench package not installed — cannot load tasks. "
                "Install with: uv pip install swebench  "
                "Or place tasks in data/swebench_lite_tasks.json"
            )
            self._all_tasks = []

        return self._all_tasks

    def _format_description(self, item: dict) -> str:
        repo = item.get("repo", "")
        issue = item.get("problem_statement", "")
        hints = item.get("hints_text", "")
        text = f"Repository: {repo}\n\nIssue:\n{issue}"
        if hints:
            text += f"\n\nHints:\n{hints}"
        return text

    # ------------------------------------------------------------------
    # Train / test split
    # ------------------------------------------------------------------

    def _ensure_splits(self) -> None:
        if self._train_ids is not None:
            return

        if self.splits_file.exists():
            self._train_ids, self._test_ids = self.load_splits()
            logger.info(
                "Loaded existing splits: %d train, %d test",
                len(self._train_ids), len(self._test_ids),
            )
            return

        tasks = self._load_tasks()
        all_ids = [t.task_id for t in tasks]
        rng = random.Random(self.random_seed)
        rng.shuffle(all_ids)
        self._train_ids = all_ids[: self.train_size]
        self._test_ids = all_ids[self.train_size : self.train_size + self.test_size]
        self.save_splits(self._train_ids, self._test_ids)
        logger.info(
            "Generated splits: %d train, %d test (seed=%d)",
            len(self._train_ids), len(self._test_ids), self.random_seed,
        )

    def get_train_tasks(self) -> list[Task]:
        self._ensure_splits()
        tasks = self._load_tasks()
        id_set = set(self._train_ids or [])
        return [t for t in tasks if t.task_id in id_set]

    def get_test_tasks(self) -> list[Task]:
        self._ensure_splits()
        tasks = self._load_tasks()
        id_set = set(self._test_ids or [])
        return [t for t in tasks if t.task_id in id_set]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """Evaluate a trajectory by extracting its patch and running SWE-Bench harness."""
        from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
        try:
            meta, steps = TrajectoryRecorder.load(trajectory_path)
            trajectory_id = meta.trajectory_id
            total_steps = len(steps)
            patch = meta.final_patch
        except Exception as e:
            logger.error("Failed to load trajectory %s: %s", trajectory_path, e)
            return BenchmarkResult(
                task_id=task.task_id,
                trajectory_id="",
                trajectory_path=trajectory_path,
                success=False,
                total_steps=0,
                metadata={"error": str(e)},
            )

        if not patch:
            logger.warning(
                "No final_patch in trajectory %s — trying to extract from steps",
                trajectory_id,
            )
            patch = self._extract_patch_from_steps(steps)

        success = False
        eval_meta: dict = {"patch_bytes": len(patch)}

        if not patch:
            logger.warning("Empty patch for task %s — marking as failure", task.task_id)
            eval_meta["reason"] = "empty_patch"
        else:
            try:
                success = self._run_swebench_eval(task, patch)
                eval_meta["harness_ran"] = True
            except Exception as e:
                logger.error("SWE-Bench eval failed for %s: %s", task.task_id, e)
                eval_meta["error"] = str(e)

        return BenchmarkResult(
            task_id=task.task_id,
            trajectory_id=trajectory_id,
            trajectory_path=trajectory_path,
            success=success,
            total_steps=total_steps,
            metadata={
                "repo": task.metadata.get("repo", ""),
                **eval_meta,
            },
        )

    def _extract_patch_from_steps(self, steps) -> str:
        """Fallback: reconstruct a best-effort patch from file-edit steps.

        Looks for steps where the observation contains a unified diff, or where
        action_content contains str_replace / create_file arguments.
        This is imprecise — prefer final_patch from TrajectoryMeta when available.
        """
        patch_lines: list[str] = []
        for step in steps:
            obs = step.observation or ""
            # Heuristic: observations that look like diffs
            if obs.startswith("--- ") or "@@" in obs or "+++ " in obs:
                patch_lines.append(obs)
        return "\n".join(patch_lines)

    def _run_swebench_eval(self, task: Task, patch: str) -> bool:
        """
        Run SWE-Bench evaluation harness for a single task.

        Requires:
          - Docker daemon running
          - `swebench` package installed (`uv pip install swebench`)
          - Internet access to pull Docker image (first run only)

        Process:
          1. Write patch to a temp file
          2. Use swebench.harness.run_evaluation to apply patch and run tests
          3. Return True if all FAIL_TO_PASS tests pass
        """
        try:
            from swebench.harness.run_evaluation import main as swe_eval_main
        except ImportError:
            logger.warning(
                "swebench not installed — cannot run Docker evaluation. "
                "Install with: uv pip install swebench"
            )
            return False

        instance_id = task.task_id
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write predictions in swebench format
            predictions_path = Path(tmpdir) / "predictions.json"
            predictions = [{
                "instance_id": instance_id,
                "model_patch": patch,
                "model_name_or_path": "mirca-act-agent",
            }]
            with open(predictions_path, "w") as f:
                json.dump(predictions, f)

            output_dir = Path(tmpdir) / "results"
            output_dir.mkdir()

            try:
                swe_eval_main(
                    dataset_name="princeton-nlp/SWE-bench_Lite",
                    split="test",
                    instance_ids=[instance_id],
                    predictions_path=str(predictions_path),
                    max_workers=1,
                    force_rebuild=False,
                    cache_level="env",
                    clean=False,
                    open_file_limit=4096,
                    run_id="mirca_eval",
                    timeout=1800,
                )
                results_file = output_dir / "results.json"
                if results_file.exists():
                    with open(results_file) as f:
                        results = json.load(f)
                    resolved = results.get("resolved_instances", [])
                    return instance_id in resolved
            except Exception as e:
                logger.error("swebench harness raised: %s", e)

        return False

    def _run_docker_eval(self, task: Task, patch: str) -> bool:
        """
        Alternative evaluation path using raw Docker exec (without swebench package).

        Pulls the task's Docker image, applies the patch, and runs the test suite.
        Returns True if exit code is 0 (all tests pass).
        """
        instance_id = task.task_id
        docker_image = f"swebench/sweb.eval.x86_64.{instance_id}:latest"

        with tempfile.TemporaryDirectory() as tmpdir:
            patch_file = Path(tmpdir) / "solution.patch"
            patch_file.write_text(patch, encoding="utf-8")

            test_cmds = task.metadata.get("test_patch", "")
            fail_to_pass = task.metadata.get("FAIL_TO_PASS", "[]")
            if isinstance(fail_to_pass, str):
                fail_to_pass = json.loads(fail_to_pass)

            if not fail_to_pass:
                logger.warning("No FAIL_TO_PASS tests for %s", instance_id)
                return False

            test_ids = " ".join(fail_to_pass)
            script = (
                f"cd /testbed && "
                f"git apply /patch/solution.patch 2>/dev/null || git apply --whitespace=fix /patch/solution.patch && "
                f"python -m pytest {test_ids} -x -q 2>&1 | tail -5"
            )

            try:
                result = subprocess.run(
                    [
                        "docker", "run", "--rm",
                        "-v", f"{tmpdir}:/patch:ro",
                        docker_image,
                        "bash", "-c", script,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                output = result.stdout + result.stderr
                logger.debug("Docker eval output for %s:\n%s", instance_id, output[-500:])
                return result.returncode == 0
            except subprocess.TimeoutExpired:
                logger.error("Docker eval timed out for %s", instance_id)
            except FileNotFoundError:
                logger.error("Docker not found — cannot run evaluation")

        return False
