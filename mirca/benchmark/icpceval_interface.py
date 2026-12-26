"""
ICPC-Eval benchmark interface.

RUC AI Box (赵鑫 lab) — 92 competitive programming problems from recent
ICPC Asia Regional Contests (2024 Chengdu).

HuggingFace: RUC-AIBOX/ICPC-Eval
Paper: https://arxiv.org/abs/2506.04894
GitHub: https://github.com/RUCAIBox/ICPC-Eval

用途：为 MIRCA 补充算法竞赛类多步代码生成/调试失败轨迹，覆盖
knowledge_boundary_exceeded / shortcut_reasoning / overconfident_hallucination
类错误——此类错误在 SWE-bench 中较少见。

评估方式：编译 + 使用标准输入运行，比较输出与 expected output。
支持 traditional（精确匹配）和 spj（Special Judge）两种题型。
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

logger = get_logger("mirca.benchmark.icpceval")

HF_DATASET_ID = "RUC-AIBOX/ICPC-Eval"

# Supported solution languages (agent can choose)
SUPPORTED_LANGUAGES = ["python", "cpp", "java"]

# Compile/run config per language
_LANG_CONFIG = {
    "python": {
        "filename": "solution.py",
        "compile": None,
        "run": ["python", "solution.py"],
    },
    "cpp": {
        "filename": "solution.cpp",
        "compile": ["g++", "-O2", "-o", "solution", "solution.cpp", "-lm"],
        "run": ["./solution"],
    },
    "java": {
        "filename": "Solution.java",
        "compile": ["javac", "Solution.java"],
        "run": ["java", "Solution"],
    },
}


class ICPCEvalInterface(BaseBenchmark):
    """
    Interface for ICPC-Eval competitive programming benchmark.

    Each task: a competitive programming problem with examples and full test cases.
    Evaluation: compile agent-generated solution, run against all test cases,
    check stdout matches expected output (exact for 'traditional', via spj for 'spj').

    Dataset fields:
        id              int     problem id
        title           str     problem title
        description     str     full problem statement
        input           str     input format spec
        output          str     output format spec
        examples        list    [{input, output}] sample test cases
        test_cases      list    [{input, output}] full evaluation test cases
        type            str     "traditional" | "spj"
        tags            list    e.g. ["dp", "graph", "geometry"]
        year            int     contest year
        time_limit_ms   int     time limit (ms)
        memory_limit_mb int     memory limit (MB)
        source          str     contest source
        problem_label   str     A/B/C/...
        spj_code        str     special judge code (if type=="spj")
    """

    name = "icpceval"

    def __init__(
        self,
        data_dir: str = "data",
        splits_file: str = "data/splits_icpceval.json",
        difficulty_tags: list[str] | None = None,
        problem_type: str | None = None,   # "traditional" or "spj" or None (all)
        preferred_language: str = "python",
        max_tasks: int | None = None,
        hf_cache_dir: str | None = None,
        train_ratio: float = 0.8,
        test_timeout_sec: int = 10,
    ):
        super().__init__(data_dir, splits_file)
        self._difficulty_tags = difficulty_tags
        self._problem_type = problem_type
        self._preferred_language = preferred_language
        self._max_tasks = max_tasks
        self._hf_cache_dir = hf_cache_dir
        self._train_ratio = train_ratio
        self._test_timeout = test_timeout_sec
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
            ptype = item.get("type", "traditional")
            if self._problem_type and ptype != self._problem_type:
                continue

            tags = item.get("tags") or []
            if self._difficulty_tags and not any(t in tags for t in self._difficulty_tags):
                continue

            pid = str(item.get("id", len(tasks)))
            label = item.get("problem_label", pid)
            year = item.get("year", "")

            # Build rich description combining problem statement + I/O format + examples
            description = self._build_description(item)

            tasks.append(Task(
                task_id=f"icpc_{year}_{label}_{pid}",
                description=description,
                metadata={
                    "problem_id": pid,
                    "title": item.get("title", ""),
                    "problem_label": label,
                    "year": year,
                    "source": item.get("source", "ICPC"),
                    "problem_type": ptype,
                    "tags": tags,
                    "time_limit_ms": item.get("time_limit_ms", 2000),
                    "memory_limit_mb": item.get("memory_limit_mb", 256),
                    "test_cases": item.get("test_cases", []),
                    "examples": item.get("examples", []),
                    "spj_code": item.get("spj_code", ""),
                    "preferred_language": self._preferred_language,
                },
            ))
            if self._max_tasks and len(tasks) >= self._max_tasks:
                break

        self._tasks = tasks
        logger.info("ICPC-Eval: %d tasks loaded", len(tasks))
        return tasks

    def _build_description(self, item: dict) -> str:
        parts = []
        title = item.get("title", "")
        if title:
            parts.append(f"## {title}\n")
        parts.append(item.get("description", ""))

        inp_fmt = item.get("input", "")
        out_fmt = item.get("output", "")
        if inp_fmt:
            parts.append(f"\n**Input format:**\n{inp_fmt}")
        if out_fmt:
            parts.append(f"\n**Output format:**\n{out_fmt}")

        examples = item.get("examples", [])
        if examples:
            parts.append("\n**Examples:**")
            for i, ex in enumerate(examples[:3], 1):
                # ex is either [input_str, output_str] or {"input":..., "output":...}
                if isinstance(ex, (list, tuple)) and len(ex) >= 2:
                    ex_in, ex_out = ex[0], ex[1]
                elif isinstance(ex, dict):
                    ex_in, ex_out = ex.get("input", ""), ex.get("output", "")
                else:
                    continue
                parts.append(f"  Example {i}:\n  Input: {str(ex_in)[:200]}\n  Output: {str(ex_out)[:200]}")

        limits = []
        tl = item.get("time_limit_ms")
        ml = item.get("memory_limit_mb")
        if tl:
            limits.append(f"Time: {tl}ms")
        if ml:
            limits.append(f"Memory: {ml}MB")
        if limits:
            parts.append(f"\n**Constraints:** {', '.join(limits)}")

        note = item.get("note", "")
        if note:
            parts.append(f"\n**Note:** {note}")

        return "\n".join(parts)

    def _load_raw_items(self) -> list[dict]:
        """Load from local cache first, fall back to HuggingFace."""
        local_path = self.data_dir / "icpceval" / "problems.json"
        if local_path.exists():
            with open(local_path, encoding="utf-8") as f:
                return json.load(f)

        local_jsonl = self.data_dir / "icpceval" / "problems.jsonl"
        if local_jsonl.exists():
            items = []
            for line in local_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    items.append(json.loads(line))
            return items

        # HuggingFace fallback
        try:
            from datasets import load_dataset, get_dataset_split_names
            # ICPC-Eval only has 'test' split (it's an eval benchmark used as task source)
            splits = get_dataset_split_names(HF_DATASET_ID, cache_dir=self._hf_cache_dir)
            split = "test" if "test" in splits else splits[0]
            ds = load_dataset(HF_DATASET_ID, split=split, cache_dir=self._hf_cache_dir)
            return list(ds)
        except Exception as e:
            raise RuntimeError(
                f"ICPC-Eval not found locally at {local_path} and HF failed.\n"
                f"Run: HF_ENDPOINT=https://hf-mirror.com "
                f"uv run python scripts/download_rucaibox_datasets.py --datasets icpc\n{e}"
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
        Evaluate by running the agent's code solution against all test cases.

        Looks for solution file next to the trajectory:
          solution.py / solution.cpp / Solution.java

        All test cases must pass for success=True.
        """
        test_cases = task.metadata.get("test_cases", [])
        if not test_cases:
            # Fall back to examples if no full test cases
            test_cases = task.metadata.get("examples", [])
        if not test_cases:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no test cases available"},
            )

        traj_path = Path(trajectory_path)
        solution_file, language = self._find_solution(traj_path)
        if solution_file is None:
            return BenchmarkResult(
                task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
                success=False, total_steps=0,
                metadata={"error": "no solution file found (looked for solution.py/.cpp/Solution.java)"},
            )

        passed, total, first_fail = self._run_tests(
            solution_file, language, test_cases,
            task.metadata.get("problem_type", "traditional"),
            task.metadata.get("spj_code", ""),
            task.metadata.get("time_limit_ms", 2000),
        )
        success = passed == total

        return BenchmarkResult(
            task_id=task.task_id, trajectory_id="", trajectory_path=trajectory_path,
            success=success, total_steps=0,
            metadata={
                "passed": passed,
                "total": total,
                "language": language,
                "first_fail": first_fail,
            },
        )

    def _find_solution(self, traj_path: Path) -> tuple[Path | None, str]:
        parent = traj_path.parent
        for lang, cfg in _LANG_CONFIG.items():
            candidate = parent / cfg["filename"]
            if candidate.exists():
                return candidate, lang
        # Also check generic names
        for f in parent.glob("solution*.py"):
            return f, "python"
        for f in parent.glob("solution*.cpp"):
            return f, "cpp"
        return None, ""

    def _run_tests(
        self,
        solution_file: Path,
        language: str,
        test_cases: list[dict],
        problem_type: str,
        spj_code: str,
        time_limit_ms: int,
    ) -> tuple[int, int, str | None]:
        """Run all test cases. Returns (passed, total, first_failure_message)."""
        cfg = _LANG_CONFIG.get(language, _LANG_CONFIG["python"])
        timeout = max(self._test_timeout, time_limit_ms / 1000 * 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sol_dst = tmp / cfg["filename"]
            sol_dst.write_text(solution_file.read_text())

            # Compile if needed
            if cfg["compile"]:
                compile_result = subprocess.run(
                    cfg["compile"], cwd=tmpdir,
                    capture_output=True, text=True, timeout=30,
                )
                if compile_result.returncode != 0:
                    return 0, len(test_cases), f"compile error: {compile_result.stderr[:300]}"

            passed = 0
            first_fail = None
            for i, tc in enumerate(test_cases):
                # tc is either [input_str, output_str] or {"input":..., "output":...}
                if isinstance(tc, (list, tuple)) and len(tc) >= 2:
                    tc_input, tc_expected = str(tc[0]), str(tc[1]).strip()
                else:
                    tc_input = tc.get("input", tc.get("stdin", ""))
                    tc_expected = tc.get("output", tc.get("stdout", "")).strip()

                try:
                    run_result = subprocess.run(
                        cfg["run"], cwd=tmpdir,
                        input=tc_input, capture_output=True, text=True,
                        timeout=timeout,
                    )
                    actual = run_result.stdout.strip()

                    if problem_type == "spj" and spj_code:
                        # Special judge: run spj(input, expected, actual) → "AC" or "WA"
                        ok = self._run_spj(spj_code, tc_input, tc_expected, actual, tmpdir)
                    else:
                        ok = actual == tc_expected

                    if ok:
                        passed += 1
                    elif first_fail is None:
                        first_fail = f"TC{i+1}: expected={tc_expected[:80]!r} got={actual[:80]!r}"
                except subprocess.TimeoutExpired:
                    if first_fail is None:
                        first_fail = f"TC{i+1}: TLE (>{timeout:.1f}s)"
                except Exception as e:
                    if first_fail is None:
                        first_fail = f"TC{i+1}: runtime error: {e}"

        return passed, len(test_cases), first_fail

    def _run_spj(
        self, spj_code: str, tc_input: str, expected: str, actual: str, tmpdir: str
    ) -> bool:
        """Run special judge code. Returns True if accepted."""
        try:
            tmp = Path(tmpdir)
            spj_file = tmp / "spj.py"
            spj_file.write_text(spj_code)
            (tmp / "spj_input.txt").write_text(tc_input)
            (tmp / "spj_expected.txt").write_text(expected)
            (tmp / "spj_actual.txt").write_text(actual)
            result = subprocess.run(
                ["python", "spj.py", "spj_input.txt", "spj_expected.txt", "spj_actual.txt"],
                cwd=tmpdir, capture_output=True, text=True, timeout=10,
            )
            return result.returncode == 0 and "AC" in result.stdout.upper()
        except Exception:
            # If spj fails, fall back to exact match
            return actual == expected
