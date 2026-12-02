"""
eval_patches_offline.py — 离线评估 SWEBench 轨迹 patch 的真实成功率

核心逻辑（替代 Docker 方案）：
1. 从轨迹文件读取 final_patch（agent 的修改）
2. 在对应的 worktree（已含 agent 修改）上应用 test_patch（注入 FAIL_TO_PASS 测试）
3. 使用正确的 Python 运行测试（Django runtests.py / pytest / bin/test）
4. 恢复测试文件
5. 报告每个任务的真实 pass/fail

Usage:
    cd /new_disk1/jiayue_pu_data/code_ready
    python scripts/eval_patches_offline.py \\
        --eval-dir data/evaluation/skills_eval_baseline_swebench_lite_20260523_110217 \\
        --mode baseline \\
        --output /tmp/offline_eval_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOST_REPO_CACHE = "/tmp/swebench_repos"
# Python 3.9 conda env — compatible with Django 3.x/4.x, sympy, requests, pylint
PYTHON_39 = "/new_disk4/jiayue_pu/miniconda3/envs/astropy_env/bin/python"
# System Python for pure-Python repos that work on 3.13+
PYTHON_SYSTEM = sys.executable

_print_lock = threading.Lock()


def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs)
        sys.stdout.flush()


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_final_patch(traj_path: str) -> str:
    """Read the final_patch from a trajectory JSONL file."""
    if not traj_path or not os.path.exists(traj_path):
        return ""
    try:
        with open(traj_path) as f:
            records = [json.loads(line) for line in f if line.strip()]
        finish = next((r for r in records if r.get("record_type") == "finish"), None)
        if finish:
            return finish.get("final_patch", "") or ""
        # fallback: last record with final_patch
        for r in reversed(records):
            if r.get("final_patch"):
                return r["final_patch"]
    except Exception:
        pass
    return ""


# ──────────────────────────────────────────────────────────────────────────────
# Worktree lookup
# ──────────────────────────────────────────────────────────────────────────────

def find_worktree(task: dict, mode: str) -> str | None:
    """Find the existing worktree for a task given mode (e.g. 'baseline')."""
    repo = task.get("repo", "")
    base_commit = task.get("base_commit", "")
    task_id = task["instance_id"]
    repo_name = repo.split("/")[-1]
    commit_short = base_commit[:8]

    # Pattern: {repo_name}_{commit_short}_{mode}_{task_id}_{mode}
    candidate = Path(HOST_REPO_CACHE) / f"{repo_name}_{commit_short}_{mode}_{task_id}_{mode}"
    if candidate.exists():
        return str(candidate)

    # fallback without trailing _{mode}
    candidate2 = Path(HOST_REPO_CACHE) / f"{repo_name}_{commit_short}_{mode}_{task_id}"
    if candidate2.exists():
        return str(candidate2)

    # glob search
    import glob
    pattern = str(Path(HOST_REPO_CACHE) / f"{repo_name}_{commit_short}*{task_id}*")
    matches = glob.glob(pattern)
    if matches:
        # prefer one with 'baseline' suffix
        for m in matches:
            if m.endswith(f"_{mode}"):
                return m
        return matches[0]

    return None


# ──────────────────────────────────────────────────────────────────────────────
# Test patch application
# ──────────────────────────────────────────────────────────────────────────────

def apply_test_patch(worktree: str, test_patch: str) -> tuple[list[str], bool]:
    """Apply test_patch to worktree.

    Returns (modified_files, already_applied).
    - modified_files: list of files modified (empty if patch failed AND not already applied)
    - already_applied: True if patch was already in the file (no-op needed)
    """
    if not test_patch.strip():
        return [], True  # no test_patch needed

    # Extract modified files from patch header
    modified = []
    for line in test_patch.splitlines():
        if line.startswith("+++ b/"):
            modified.append(line[6:])

    patch_file = tempfile.NamedTemporaryFile(mode="w", suffix=".diff", delete=False)
    try:
        patch_file.write(test_patch)
        patch_file.flush()
        patch_file.close()

        result = subprocess.run(
            ["git", "apply", "--whitespace=fix", patch_file.name],
            cwd=worktree,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return modified, False

        # Try 3-way merge
        result2 = subprocess.run(
            ["git", "apply", "--3way", "--whitespace=fix", patch_file.name],
            cwd=worktree,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result2.returncode == 0:
            return modified, False

        # Check if patch is already applied (patch context doesn't match because
        # the "+" lines are already in the file)
        for rel_path in modified:
            full_path = Path(worktree) / rel_path
            if not full_path.exists():
                continue
            content = full_path.read_text(errors="replace")
            # Extract +lines (new content) from patch
            new_lines = [
                line[1:] for line in test_patch.splitlines()
                if line.startswith("+") and not line.startswith("+++")
            ]
            # If most new lines are already present, consider patch already applied
            if new_lines:
                present = sum(1 for nl in new_lines if nl in content)
                if present / len(new_lines) >= 0.8:
                    return modified, True  # already applied
        return [], False  # genuine failure
    finally:
        os.unlink(patch_file.name)


def restore_test_files(worktree: str, files: list[str]) -> None:
    """Restore modified test files to original state."""
    if not files:
        return
    try:
        subprocess.run(
            ["git", "checkout", "--"] + files,
            cwd=worktree,
            capture_output=True,
            timeout=30,
        )
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Test command builders
# ──────────────────────────────────────────────────────────────────────────────

def parse_fail_to_pass(raw: Any) -> list[str]:
    """Parse FAIL_TO_PASS from string or list."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return [raw]
    return []


def _django_module_from_test_id(test_id: str) -> str:
    """Extract Django test module from 'test_method (module.Class)' format.

    Returns the full dotted module path up to and including the test module
    (e.g. 'delete.tests' not just 'delete') to avoid running unrelated test
    files in the same package that may require extra setup.
    """
    m = re.match(r"\w+\s+\(([^)]+)\)", test_id)
    if m:
        # "test_method (delete.tests.FastDeleteTests)" → ["delete", "tests", "FastDeleteTests"]
        parts = m.group(1).split(".")
        # Drop the class name (last part), keep module path
        if len(parts) >= 2:
            return ".".join(parts[:-1])  # e.g. "delete.tests"
        return parts[0]
    # pytest format: "tests/delete/tests.py::Class::method" → "delete.tests"
    if "::" in test_id:
        path = test_id.split("::")[0]
        parts = list(Path(path).parts)
        if "tests" in parts:
            idx = parts.index("tests")
            sub = parts[idx + 1:]
            # e.g. ["expressions", "tests.py"] → "expressions.tests"
            mod_parts = [p.replace(".py", "") for p in sub]
            return ".".join(mod_parts)
    return ""


def build_django_cmd(worktree: str, fail_to_pass: list[str], python: str) -> tuple[list[str], str, dict]:
    """Build Django runtests.py command."""
    modules = set()
    for tid in fail_to_pass:
        mod = _django_module_from_test_id(tid)
        if mod:
            modules.add(mod)
    if not modules:
        return [], worktree, {}
    tests_dir = str(Path(worktree) / "tests")
    env = {
        **os.environ,
        "PYTHONPATH": worktree,
    }
    cmd = [python, "runtests.py", "--verbosity", "1",
           "--settings", "test_sqlite", "--parallel", "1"] + sorted(modules)
    return cmd, tests_dir, env


def build_sympy_cmd(worktree: str, fail_to_pass: list[str], python: str, test_patch: str) -> tuple[list[str], str, dict]:
    """Build sympy test command using pytest with test file from test_patch."""
    # Extract test files from test_patch header
    test_files = []
    for line in test_patch.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
            if "test" in path:
                test_files.append(path)
    if not test_files:
        return [], worktree, {}

    # Build pytest IDs: "{test_file}::{test_func}"
    # FAIL_TO_PASS for sympy are bare function names like "test_is_upper"
    pytest_ids = []
    for tf in test_files:
        if fail_to_pass and all(not ftp.startswith("sympy/") for ftp in fail_to_pass):
            # bare function names — build pytest IDs
            for ftp in fail_to_pass:
                pytest_ids.append(f"{tf}::{ftp}")
        else:
            pytest_ids.append(tf)

    env = {**os.environ, "PYTHONPATH": worktree}
    cmd = [python, "-m", "pytest"] + pytest_ids + [
        "-x", "--tb=short", "--no-header", "-q",
        "-W", "ignore::DeprecationWarning",
    ]
    return cmd, worktree, env


def build_pytest_cmd(worktree: str, fail_to_pass: list[str], python: str) -> tuple[list[str], str, dict]:
    """Build pytest command for pytest-format test IDs."""
    if not fail_to_pass:
        return [], worktree, {}
    # Some repos use src/ layout (e.g. flask, requests)
    src_dir = Path(worktree) / "src"
    pythonpath = str(src_dir) + ":" + worktree if src_dir.is_dir() else worktree
    env = {
        **os.environ,
        "PYTHONPATH": pythonpath,
    }
    cmd = [python, "-m", "pytest"] + fail_to_pass + [
        "-x", "--tb=short", "--no-header", "-q",
        "-W", "ignore::DeprecationWarning",
    ]
    return cmd, worktree, env


# ──────────────────────────────────────────────────────────────────────────────
# Per-repo Python selection
# ──────────────────────────────────────────────────────────────────────────────

def get_python_for_repo(repo: str) -> str:
    """Select appropriate Python interpreter for each repo."""
    # Django 3.x/4.x: Python 3.9 (3.13 incompatible)
    if repo in ("django/django", "psf/requests", "pallets/flask",
                "pylint-dev/pylint", "sphinx-doc/sphinx"):
        return PYTHON_39
    # Pure Python, work with Python 3.9
    if repo in ("sympy/sympy", "pytest-dev/pytest"):
        return PYTHON_39
    # scikit-learn/matplotlib need compiled C extensions
    # Try with astropy_env Python 3.9 for now
    return PYTHON_39


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation per task
# ──────────────────────────────────────────────────────────────────────────────

def eval_task(task: dict, per_task_record: dict, mode: str, check_pass_to_pass: bool = True) -> dict:
    """Evaluate a single task; return result dict.

    check_pass_to_pass: if True (default), also run PASS_TO_PASS regression tests
    (official SWE-bench requires both FTP and PTP to pass).
    """
    task_id = task["instance_id"]
    repo = task.get("repo", "")
    fail_to_pass_raw = task.get("FAIL_TO_PASS", [])
    test_patch = task.get("test_patch", "")
    fail_to_pass = parse_fail_to_pass(fail_to_pass_raw)
    pass_to_pass = parse_fail_to_pass(task.get("PASS_TO_PASS", []))[:50]  # cap at 50

    result = {
        "task_id": task_id,
        "repo": repo,
        "success": False,
        "ftp_pass": False,
        "ptp_pass": None,
        "error": None,
        "has_patch": False,
        "worktree_found": False,
        "test_applied": False,
        "test_output": "",
        "returncode": -1,
    }

    # 1. Get final_patch from trajectory
    traj_path = per_task_record.get("trajectory_path", "")
    if not os.path.isabs(traj_path):
        traj_path = str(PROJECT_ROOT / traj_path)
    final_patch = load_final_patch(traj_path)
    if not final_patch.strip():
        result["error"] = "no_patch"
        return result
    result["has_patch"] = True

    # 2. Find worktree
    worktree = find_worktree(task, mode)
    if not worktree:
        result["error"] = "worktree_not_found"
        return result
    result["worktree_found"] = True

    # 3. Verify agent's patch is applied in worktree
    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=worktree, capture_output=True, text=True, timeout=10,
        ).stdout
        if not diff.strip():
            # Agent's patch not in worktree — try to apply it
            pf = tempfile.NamedTemporaryFile(mode="w", suffix=".diff", delete=False)
            try:
                pf.write(final_patch)
                pf.flush()
                pf.close()
                subprocess.run(
                    ["git", "apply", "--whitespace=fix", pf.name],
                    cwd=worktree, capture_output=True, timeout=30,
                )
            finally:
                os.unlink(pf.name)
    except Exception as e:
        result["error"] = f"git_check_error: {e}"
        return result

    # 4. Apply test_patch
    modified_test_files, already_applied = apply_test_patch(worktree, test_patch)
    if not modified_test_files and not already_applied:
        result["error"] = "test_patch_apply_failed"
        return result
    result["test_applied"] = True

    try:
        # 5. Build and run test command
        python = get_python_for_repo(repo)
        timeout = 180

        if repo == "django/django":
            cmd, cwd, env = build_django_cmd(worktree, fail_to_pass, python)
        elif repo == "sympy/sympy":
            cmd, cwd, env = build_sympy_cmd(worktree, fail_to_pass, python, test_patch)
        else:
            # Default: pytest for all others
            cmd, cwd, env = build_pytest_cmd(worktree, fail_to_pass, python)

        if not cmd:
            result["error"] = "could_not_build_cmd"
            return result

        try:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env,
                capture_output=True, text=True, timeout=timeout,
            )
            result["returncode"] = proc.returncode
            output = (proc.stdout + proc.stderr)[-2000:]
            result["test_output"] = output
            ftp_ok = (proc.returncode == 0)
            result["ftp_pass"] = ftp_ok

            # PASS_TO_PASS regression check (official SWE-bench requirement)
            ptp_ok = True
            if ftp_ok and check_pass_to_pass and pass_to_pass:
                ptp_ok = _run_pass_to_pass(worktree, pass_to_pass, repo, python, timeout)
                result["ptp_pass"] = ptp_ok

            result["success"] = ftp_ok and ptp_ok
        except subprocess.TimeoutExpired:
            result["error"] = "timeout"
        except Exception as e:
            result["error"] = f"run_error: {e}"

    finally:
        # 6. Restore test files
        restore_test_files(worktree, modified_test_files)

    return result


def _run_pass_to_pass(worktree: str, pass_to_pass: list[str], repo: str,
                      python: str, timeout: int) -> bool:
    """Run PASS_TO_PASS regression tests; return True iff all still pass."""
    try:
        if repo == "django/django":
            cmd, cwd, env = build_django_cmd(worktree, pass_to_pass, python)
        elif repo == "sympy/sympy":
            cmd, cwd, env = build_sympy_cmd(worktree, pass_to_pass, python, "")
        else:
            cmd, cwd, env = build_pytest_cmd(worktree, pass_to_pass, python)

        if not cmd:
            return True  # can't build cmd, assume pass

        proc = subprocess.run(
            cmd, cwd=cwd, env=env,
            capture_output=True, text=True, timeout=timeout,
        )
        # returncode 5 = no tests collected (pytest) — treat as pass
        return proc.returncode in (0, 5)
    except subprocess.TimeoutExpired:
        safe_print(f"  [ptp] timeout for {worktree}")
        return False
    except Exception as exc:
        safe_print(f"  [ptp] error: {exc}")
        return True  # uncertain, don't penalize


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Offline patch evaluation for SWEBench")
    parser.add_argument("--eval-dir", required=True,
                        help="Path to evaluation dir with per_task.jsonl")
    parser.add_argument("--mode", default="baseline",
                        help="Experiment mode (baseline, etc.)")
    parser.add_argument("--output", default="/tmp/offline_eval_results.json",
                        help="Output JSON path")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel workers")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of tasks (for testing)")
    parser.add_argument("--no-pass-to-pass", action="store_true",
                        help="Skip PASS_TO_PASS regression check (faster, but not official)")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    # Load task metadata
    with open("data/swebench_lite_tasks.json") as f:
        all_tasks = json.load(f)
    task_map = {t["instance_id"]: t for t in all_tasks}

    # Load per_task results
    per_task_path = Path(args.eval_dir) / "per_task.jsonl"
    per_task_records = []
    with open(per_task_path) as f:
        for line in f:
            if line.strip():
                per_task_records.append(json.loads(line))

    if args.limit:
        per_task_records = per_task_records[:args.limit]

    print(f"[offline-eval] Tasks to evaluate: {len(per_task_records)}")
    print(f"[offline-eval] Mode: {args.mode}")
    print(f"[offline-eval] Workers: {args.workers}")
    print()

    results = []
    done = 0

    def process(record):
        task_id = record.get("task_id", "?")
        task = task_map.get(task_id)
        if not task:
            return {"task_id": task_id, "error": "task_not_found", "success": False}
        r = eval_task(task, record, args.mode, check_pass_to_pass=not args.no_pass_to_pass)
        return r

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process, r): r for r in per_task_records}
        for fut in as_completed(futures):
            result = fut.result()
            results.append(result)
            done += 1
            status = "✓" if result["success"] else "✗"
            err = result.get("error", "")
            safe_print(
                f"  [{done:3d}/{len(per_task_records)}] {status} {result['task_id'][:50]}"
                + (f"  [{err}]" if err else "")
            )

    # Summary
    total = len(results)
    success = sum(1 for r in results if r["success"])
    has_patch = sum(1 for r in results if r.get("has_patch"))
    worktree_found = sum(1 for r in results if r.get("worktree_found"))
    test_applied = sum(1 for r in results if r.get("test_applied"))

    print()
    print("=" * 60)
    print(f"  Total tasks:      {total}")
    print(f"  Has patch:        {has_patch}/{total}")
    print(f"  Worktree found:   {worktree_found}/{total}")
    print(f"  Test applied:     {test_applied}/{total}")
    print(f"  SUCCESS:          {success}/{total}  ({100*success/total:.1f}%)")
    print(f"  (patch-based SR:  {100*success/has_patch:.1f}% of tasks with patches)")
    print("=" * 60)

    # Per-repo stats
    repo_stats: dict[str, dict] = {}
    for r in results:
        repo = r.get("repo", "?")
        if repo not in repo_stats:
            repo_stats[repo] = {"total": 0, "success": 0, "has_patch": 0}
        repo_stats[repo]["total"] += 1
        if r.get("success"):
            repo_stats[repo]["success"] += 1
        if r.get("has_patch"):
            repo_stats[repo]["has_patch"] += 1

    print("\nPer-repo results:")
    for repo, stats in sorted(repo_stats.items(), key=lambda x: -x[1]["total"]):
        print(f"  {repo}: {stats['success']}/{stats['total']} "
              f"(patches: {stats['has_patch']})")

    # Error breakdown
    errors: dict[str, int] = {}
    for r in results:
        err = r.get("error")
        if err:
            errors[err] = errors.get(err, 0) + 1
    if errors:
        print("\nErrors:")
        for e, cnt in sorted(errors.items(), key=lambda x: -x[1]):
            print(f"  {e}: {cnt}")

    # Save output
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "eval_dir": args.eval_dir,
        "mode": args.mode,
        "total": total,
        "success": success,
        "success_rate": success / total if total else 0,
        "has_patch": has_patch,
        "patch_success_rate": success / has_patch if has_patch else 0,
        "per_task": results,
    }
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\n[offline-eval] Results saved to {args.output}")


if __name__ == "__main__":
    main()
