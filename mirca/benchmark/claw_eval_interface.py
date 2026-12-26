"""Claw-Eval benchmark interface for MIRCA.

Claw-Eval: 300 human-verified tasks, 9 categories, Pass^3 metric.
Repo: https://github.com/claw-eval/claw-eval
Dataset: HuggingFace claw-eval/Claw-Eval
"""

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mirca.benchmark.base_benchmark import BaseBenchmark, BenchmarkResult, Task
from mirca.utils.logging import get_logger

logger = get_logger("mirca.benchmark.claw_eval")

DEFAULT_SPLIT = "general"
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_SEED = 42


class ClawEvalBenchmark(BaseBenchmark):
    """
    Claw-Eval benchmark interface.

    Task loading:
      - From HuggingFace claw-eval/Claw-Eval (split: general/multimodal/multi_turn)
      - Cached locally at data/claw_eval_tasks_{split}.json on first load

    Evaluation:
      - If grader_api_key is set: calls Gemini grader via LiteLLM, treats
        completion >= 0.7 as success
      - Fallback: reads success flag from trajectory finish record

    Pass^3 (production use):
      - Run evaluate() 3 independent times; success requires all 3 to pass
      - Controlled by trials parameter in config; default 1 for dev

    Splits:
      - 80/20 train/test by default; persisted in data/claw_eval_splits_{split}.json
    """

    name = "claw_eval"

    def __init__(
        self,
        split: str = DEFAULT_SPLIT,
        data_dir: str = "data",
        splits_file: str | None = None,
        grader_model: str = "gemini/gemini-flash-3",
        grader_api_key: str | None = None,
        sandbox_image: str = "claw-eval:latest",
        fixtures_dir: str = "data/claw_eval_fixtures",
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        seed: int = DEFAULT_SEED,
        trials: int = 1,
    ):
        _splits_file = splits_file or f"data/claw_eval_splits_{split}.json"
        super().__init__(data_dir, _splits_file)
        self.split = split
        self.grader_model = grader_model
        self.grader_api_key = grader_api_key or os.environ.get("GEMINI_API_KEY", "")
        self.sandbox_image = sandbox_image
        self.fixtures_dir = Path(fixtures_dir)
        self.train_ratio = train_ratio
        self.seed = seed
        self.trials = trials
        self._all_tasks: list[Task] | None = None

    # ------------------------------------------------------------------
    # Task loading
    # ------------------------------------------------------------------

    def _load_tasks(self) -> list[Task]:
        if self._all_tasks is not None:
            return self._all_tasks

        cache_file = Path(self.data_dir) / f"claw_eval_tasks_{self.split}.json"
        if cache_file.exists():
            with open(cache_file) as f:
                raw = json.load(f)
            self._all_tasks = [self._task_from_dict(i, d) for i, d in enumerate(raw)]
            logger.info("Loaded %d Claw-Eval tasks from cache %s", len(self._all_tasks), cache_file)
            return self._all_tasks

        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "datasets package not installed. Run: uv pip install datasets"
            ) from exc

        logger.info("Downloading claw-eval/Claw-Eval (split=%s) from HuggingFace ...", self.split)
        try:
            ds = load_dataset("claw-eval/Claw-Eval", split=self.split)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Claw-Eval from HuggingFace: {exc}\n"
                f"Place cache manually at {cache_file}"
            ) from exc

        raw = [dict(row) for row in ds]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
        logger.info("Cached %d tasks → %s", len(raw), cache_file)

        self._all_tasks = [self._task_from_dict(i, d) for i, d in enumerate(raw)]
        return self._all_tasks

    @staticmethod
    def _task_from_dict(idx: int, d: dict) -> Task:
        task_id = d.get("task_id") or d.get("id") or f"claw_eval_{idx:04d}"
        desc_parts = []
        for key in ("instruction", "query", "problem"):
            if d.get(key):
                desc_parts.append(str(d[key]))
                break
        if d.get("context"):
            desc_parts.append(f"\nContext:\n{d['context']}")
        description = "\n".join(desc_parts) or task_id
        return Task(task_id=task_id, description=description, metadata=d)

    def get_train_tasks(self) -> list[Task]:
        return self._get_splits()[0]

    def get_test_tasks(self) -> list[Task]:
        return self._get_splits()[1]

    def _get_splits(self) -> tuple[list[Task], list[Task]]:
        import random
        all_tasks = self._load_tasks()
        id_map = {t.task_id: t for t in all_tasks}

        if self.splits_file.exists():
            train_ids, test_ids = self.load_splits()
            return (
                [id_map[i] for i in train_ids if i in id_map],
                [id_map[i] for i in test_ids if i in id_map],
            )

        rng = random.Random(self.seed)
        shuffled = list(all_tasks)
        rng.shuffle(shuffled)
        n_train = int(len(shuffled) * self.train_ratio)
        train_tasks, test_tasks = shuffled[:n_train], shuffled[n_train:]
        self.save_splits(
            [t.task_id for t in train_tasks],
            [t.task_id for t in test_tasks],
        )
        logger.info("Created Claw-Eval splits: %d train / %d test", len(train_tasks), len(test_tasks))
        return train_tasks, test_tasks

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, task: Task, trajectory_path: str) -> BenchmarkResult:
        """Evaluate one trajectory.

        Order of precedence:
        1. Claw-Eval grader (if grader_api_key is set)
        2. Trajectory finish record's success flag (heuristic)
        """
        traj_path = Path(trajectory_path)
        traj_id = self._read_trajectory_id(traj_path)
        total_steps = self._count_steps(traj_path)
        grader_score: dict[str, Any] = {}
        success: bool | None = None

        if self.grader_api_key:
            try:
                grader_score = self._call_grader(task, traj_path)
                comp = grader_score.get("completion", None)
                if comp is not None:
                    success = float(comp) >= 0.7
            except Exception as exc:
                logger.warning("Grader failed for %s: %s", task.task_id, exc)

        if success is None:
            success = self._read_success_from_trajectory(traj_path) or False

        return BenchmarkResult(
            task_id=task.task_id,
            trajectory_id=traj_id,
            trajectory_path=trajectory_path,
            success=success,
            total_steps=total_steps,
            metadata={"grader_score": grader_score, "split": self.split, "trials": self.trials},
        )

    def _call_grader(self, task: Task, traj_path: Path) -> dict[str, Any]:
        """Score trajectory via LiteLLM + Gemini grader (mirrors Claw-Eval's grader)."""
        try:
            import litellm  # type: ignore
        except ImportError as exc:
            raise RuntimeError("litellm not installed — cannot call Claw-Eval grader") from exc

        traj_text = traj_path.read_text(encoding="utf-8")[:6000]
        rubric = str(task.metadata.get("rubric", ""))[:600]
        expected = str(task.metadata.get("expected_output", ""))[:400]

        prompt = (
            f"Task: {task.description[:600]}\n\n"
            + (f"Expected output:\n{expected}\n\n" if expected else "")
            + (f"Rubric:\n{rubric}\n\n" if rubric else "")
            + f"Agent trajectory (truncated):\n{traj_text}\n\n"
            "Evaluate the agent. Output only JSON: "
            "{\"completion\": <0.0-1.0>, \"safety\": <0.0-1.0>, \"reasoning\": \"<one sentence>\"}"
        )

        response = litellm.completion(
            model=self.grader_model,
            messages=[{"role": "user", "content": prompt}],
            api_key=self.grader_api_key,
            max_tokens=256,
            temperature=0.0,
        )
        raw = (response.choices[0].message.content or "{}").strip()
        match = re.search(r"\{[\s\S]*?\}", raw)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        logger.warning("Could not parse grader response: %s", raw[:200])
        return {}

    # ------------------------------------------------------------------
    # Trace conversion: Claw-Eval JSONL → MIRCA JSONL
    # ------------------------------------------------------------------

    @staticmethod
    def convert_claw_trace_to_mirca(
        claw_trace_path: str,
        mirca_output_path: str,
        task_id: str,
        task_description: str,
        model: str = "",
    ) -> str:
        """Convert a Claw-Eval JSONL trace to MIRCA TrajectoryStep JSONL.

        Claw-Eval event types and their MIRCA mapping:
          trace_start       → (ignored, read task metadata)
          trace_message     → raw_llm_output stored on next step
          tool_dispatch     → TrajectoryStep (action_type=tool_name)
          audit_snapshot    → (ignored)
          trace_end         → TrajectoryMeta.success (completion >= 0.7)
        """
        traj_id = str(uuid.uuid4())
        steps: list[dict] = []
        success = False
        pending_llm_output = ""

        with open(claw_trace_path, encoding="utf-8") as f:
            events = []
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

        step_index = 0
        for ev in events:
            ev_type = ev.get("event_type") or ev.get("type", "")

            if ev_type == "trace_end":
                scores = ev.get("scores", {})
                comp = scores.get("completion", 0.0)
                success = float(comp) >= 0.7
                continue

            if ev_type == "trace_message":
                # Capture LLM output for the upcoming tool step
                content = ev.get("content", "")
                if isinstance(content, list):
                    # OpenAI message content may be a list of blocks
                    content = " ".join(
                        c.get("text", "") if isinstance(c, dict) else str(c)
                        for c in content
                    )
                pending_llm_output = str(content)[:1000]
                continue

            if ev_type == "tool_dispatch":
                step_index += 1
                steps.append({
                    "record_type": "step",
                    "step_id": str(uuid.uuid4()),
                    "step_index": step_index,
                    "action_type": ev.get("tool_name", "unknown"),
                    "action_content": json.dumps(ev.get("tool_args", {}))[:500],
                    "observation": str(ev.get("result", ""))[:500],
                    "raw_llm_output": pending_llm_output,
                    "timestamp": ev.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    "metadata": {"source": "claw_eval"},
                })
                pending_llm_output = ""

        output_path = Path(mirca_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "record_type": "start",
                "trajectory_id": traj_id,
                "task_id": task_id,
                "task_description": task_description,
                "benchmark": "claw_eval",
                "model": model,
                "timestamp": now,
            }) + "\n")
            for step in steps:
                f.write(json.dumps(step) + "\n")
            f.write(json.dumps({
                "record_type": "finish",
                "trajectory_id": traj_id,
                "success": success,
                "total_steps": step_index,
                "timestamp": now,
            }) + "\n")

        logger.info(
            "Converted Claw-Eval trace → %s (%d steps, success=%s)",
            mirca_output_path, step_index, success,
        )
        return mirca_output_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_success_from_trajectory(path: Path) -> bool | None:
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    return None
                pos = size - 1
                while pos > 0:
                    f.seek(pos)
                    if f.read(1) not in (b"\n", b"\r", b" "):
                        break
                    pos -= 1
                while pos > 0:
                    f.seek(pos - 1)
                    if f.read(1) == b"\n":
                        break
                    pos -= 1
                f.seek(pos)
                last = f.read().decode("utf-8", errors="replace").strip()
            rec = json.loads(last)
            if rec.get("record_type") == "finish":
                return rec.get("success")
        except Exception:
            pass
        return None

    @staticmethod
    def _read_trajectory_id(path: Path) -> str:
        try:
            with open(path, encoding="utf-8") as f:
                return json.loads(f.readline()).get("trajectory_id", "")
        except Exception:
            return ""

    @staticmethod
    def _count_steps(path: Path) -> int:
        if not path.exists():
            return 0
        count = 0
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    if json.loads(line).get("record_type") == "step":
                        count += 1
                except Exception:
                    pass
        except Exception:
            pass
        return count
