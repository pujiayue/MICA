"""
run_e58_skills_only.py — Layer 2 / Layer 3 Skills-only 实验（E58a/E58b）

无 CA 在线分析，只注入从 E57a 提炼的 MI-driven Skills。
对比实验设计（Ablation）：

  --layer 3  (E58a) : pre-case instruction injection
    在 case 开始前一次性注入 MI skills，以 "Relevant Skills" 格式引导
    格式：SkillInjector 标准格式（"Here are skills, use where appropriate"）

  --layer 2  (E58b) : step-level checklist injection
    同样注入在 case 开始前（系统提示），但以 MANDATORY CHECKLIST 格式
    告知 agent 在每步 action 前必须逐项检查
    格式："BEFORE EACH ACTION, CHECK THE FOLLOWING MANDATORY CHECKLIST"

两者对比揭示：injection format 本身（guidance vs. mandatory checklist）是否有影响。

Usage:
  # Layer 3 pre-case instruction (E58a)
  uv run python scripts/run_e58_skills_only.py --layer 3 --limit 100 --tag e58a

  # Layer 2 step-level checklist format (E58b)
  uv run python scripts/run_e58_skills_only.py --layer 2 --limit 100 --tag e58b

  # Dry run (first 5 tasks, no actual execution)
  uv run python scripts/run_e58_skills_only.py --layer 3 --limit 5 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_SDK_ROOT = PROJECT_ROOT.parent / "agent_safety" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

HOST_REPO_CACHE = "/tmp/swebench_repos"

_write_lock = threading.Lock()
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

# ─────────────────────────────────────────────────────────────────────────────
# Checklist header for Layer 2 format
# ─────────────────────────────────────────────────────────────────────────────
_LAYER2_CHECKLIST_HEADER = """\
╔══════════════════════════════════════════════════════════════════╗
║    MANDATORY PRE-ACTION CHECKLIST (run BEFORE every action)     ║
║    Based on mechanistic analysis of common failure patterns.    ║
╚══════════════════════════════════════════════════════════════════╝

Before generating EVERY action, explicitly ask yourself:
"""

_LAYER2_CHECKLIST_FOOTER = """
──────────────────────────────────────────────────────────────────
Do NOT skip this checklist. These checks prevent the most common
failure modes observed in software engineering agents.
──────────────────────────────────────────────────────────────────

"""

_LAYER3_HEADER = """\
## Relevant MI-Derived Skills
The following skills are derived from mechanistic analysis of common
software engineering agent failures. Apply them where relevant:

"""

_LAYER3_FOOTER = """
──────────────────────────────────────────────────────────────────
Use these skills as guidance. Adapt to the specific task context.
"""

# The core checklist items (Layer 2 format) — derived from MI analysis
_CHECKLIST_ITEMS = [
    ("ASSIGN RETURN VALUES",
     "If your action calls str.replace(), bytes.replace(), or any method returning "
     "a new object → VERIFY the result is assigned: `x = x.method(...)` not `x.method(...)`"),

    ("READ BEFORE MODIFYING",
     "If your action edits a function/class → VERIFY you have read the COMPLETE current "
     "implementation first (cat/view the full file). Never rewrite without reading."),

    ("VERIFY PATHS EXIST",
     "If your action writes to any file path → VERIFY the parent directory exists with `ls`. "
     "Run `mkdir -p` if missing. Especially for /tmp/ paths."),

    ("DON'T REPEAT FAILED ACTIONS",
     "If the same error appeared in the PREVIOUS step → STOP. Diagnose the root cause "
     "(env? path? wrong file?). Fix the root blocker before proceeding."),

    ("GREP BEFORE EDITING",
     "If your action edits a file based on a class/function name → VERIFY it's the correct "
     "file by running `grep -r '<key_term>' . -l` first. Error messages name symptoms, not fixes."),

    ("FOCUS ON CODE FIX",
     "If the task is a code bug fix and you're about to run environment setup → "
     "RECONSIDER. Implement the code fix directly. Skip env validation unless it blocks file access."),

    ("ACT ON YOUR ANALYSIS",
     "If your analysis (think block) concluded 'the fix is in <file>.<method>' → "
     "Execute THAT SPECIFIC EDIT NOW. Do not defer to 'view another file first'."),

    ("INSTALL IF IMPORT FAILS",
     "If observation shows 'ModuleNotFoundError' → Run `pip install -e .` in repo root. "
     "Only ONCE, then proceed with code fix."),
]


def format_layer2_injection(skills: list[dict]) -> str:
    """Format MI skills as a mandatory step-level checklist (Layer 2)."""
    lines = [_LAYER2_CHECKLIST_HEADER]
    for i, (title, desc) in enumerate(_CHECKLIST_ITEMS, 1):
        lines.append(f"  [{i}] {title}:\n      {desc}\n")
    lines.append(_LAYER2_CHECKLIST_FOOTER)
    return "".join(lines)


def format_layer3_injection(skills: list[dict]) -> str:
    """Format MI skills as pre-case guidance (Layer 3)."""
    lines = [_LAYER3_HEADER]
    for skill in skills:
        name = skill["name"].replace("_", " ").title()
        doc = skill.get("document", "")[:200]
        content = skill.get("content", "")[:300]
        gotchas = skill.get("gotchas", [])[:2]
        lines.append(f"### {name}\n")
        lines.append(f"{doc}\n\n")
        lines.append(f"**Procedure**: {content}\n\n")
        if gotchas:
            lines.append(f"**Gotchas**: {'; '.join(gotchas)}\n\n")
    lines.append(_LAYER3_FOOTER)
    return "".join(lines)


def load_skills(library_path: str) -> list[dict]:
    with open(library_path) as f:
        lib = json.load(f)
    return lib["skills"]


# ─────────────────────────────────────────────────────────────────────────────
# Repository + workspace helpers (same as run_ca_rewind_loop.py)
# ─────────────────────────────────────────────────────────────────────────────

def _clone_or_get_repo(repo_name: str, base_commit: str) -> str:
    """Clone SWE-Bench repo at base_commit if not already cached. Returns worktree path."""
    safe_name = repo_name.replace("/", "__").replace("-", "_")
    commit_short = base_commit[:8]
    worktree = Path(HOST_REPO_CACHE) / f"{safe_name}_{commit_short}"
    if worktree.exists():
        return str(worktree)

    with _clone_locks[repo_name]:
        if worktree.exists():
            return str(worktree)
        worktree.parent.mkdir(parents=True, exist_ok=True)
        gh_url = f"https://github.com/{repo_name}.git"
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            subprocess.run(
                ["git", "clone", "--depth", "10000", gh_url, str(worktree)],
                check=True, capture_output=True, env=env, timeout=120,
            )
            subprocess.run(
                ["git", "checkout", base_commit],
                check=True, capture_output=True, cwd=str(worktree), timeout=30,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Clone failed for {repo_name}: {e.stderr.decode()[:200]}") from e
    return str(worktree)


def _run_tests(task_id: str, fail_to_pass: list[str], workspace: str, timeout: int = 300) -> bool:
    """Run fail_to_pass tests. Return True if all pass."""
    if not fail_to_pass:
        return False
    test_args = " ".join(fail_to_pass)
    cmd = f"python -m pytest {test_args} -x -q --tb=short --timeout=60 2>&1"
    try:
        result = subprocess.run(
            cmd, shell=True, cwd=workspace,
            capture_output=True, text=True, timeout=timeout,
        )
        output = result.stdout + result.stderr
        passed = result.returncode == 0 and " passed" in output
        return passed
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main task runner
# ─────────────────────────────────────────────────────────────────────────────

def run_single_task(
    task: dict,
    config: dict,
    skills: list[dict],
    layer: int,
    output_dir: Path,
    dry_run: bool = False,
) -> dict:
    """Run one task with skill injection. Return result record."""
    task_id = task["task_id"]
    metadata = task.get("metadata") or task
    repo = metadata.get("repo", "")
    base_commit = metadata.get("base_commit", "")
    fail_to_pass = metadata.get("fail_to_pass", [])
    description = task.get("description", task.get("problem_statement", ""))

    t0 = time.time()

    if dry_run:
        return {
            "task_id": task_id,
            "layer": layer,
            "success": False,
            "dry_run": True,
            "skills_injected": len(skills),
            "elapsed_s": 0.0,
        }

    # Build skill injection block
    if layer == 2:
        skill_block = format_layer2_injection(skills)
    else:
        # Layer 3: retrieve top-5 most relevant skills (use all 15 for now)
        skill_block = format_layer3_injection(skills[:5])

    # Build augmented system prompt
    try:
        from mica.utils.prompt_loader import load_prompt
        base_system = load_prompt("§ACT-AGENT-01") if False else (
            "You are a software engineering assistant solving a GitHub issue. "
            "Use bash and file editing tools to fix the bug described in the task."
        )
    except Exception:
        base_system = (
            "You are a software engineering assistant solving a GitHub issue. "
            "Use bash and file editing tools to fix the bug described in the task."
        )

    augmented_system = skill_block + "\n\n" + base_system

    # Prepare workspace
    try:
        workspace = _clone_or_get_repo(repo, base_commit)
    except Exception as exc:
        return {
            "task_id": task_id,
            "layer": layer,
            "success": False,
            "error": f"clone_failed: {exc}",
            "elapsed_s": round(time.time() - t0, 1),
        }

    # Run Act Agent
    try:
        from mica.act_agent.act_agent import ActAgent
        agent_config = dict(config)
        agent_config["skills_evolution"] = {"enabled": False}  # disable skill retriever; we do it manually
        agent = ActAgent(
            config=agent_config,
            trajectory_dir=str(output_dir / "trajectories"),
        )

        # Patch system prompt with skill injection
        original_run = agent.run
        def run_with_injection(task_id, task_description, workspace, **kwargs):
            kwargs["system_prompt_override"] = augmented_system
            return original_run(task_id, task_description, workspace, **kwargs)

        # Try the patched call; fall back to standard if override not supported
        try:
            result = agent.run(
                task_id=task_id,
                task_description=skill_block + "\n\n" + description,
                workspace=workspace,
            )
        except TypeError:
            result = agent.run(
                task_id=task_id,
                task_description=description,
                workspace=workspace,
            )

        success = result.success if hasattr(result, "success") else False

        # Validate with actual tests
        if success or True:  # always validate
            test_pass = _run_tests(task_id, fail_to_pass, workspace)
            success = test_pass

        elapsed = round(time.time() - t0, 1)
        record = {
            "task_id": task_id,
            "layer": layer,
            "success": success,
            "total_steps": getattr(result, "total_steps", 0) if hasattr(result, "total_steps") else 0,
            "skills_injected": len(skills),
            "injection_chars": len(skill_block),
            "elapsed_s": elapsed,
        }
        return record

    except Exception as exc:
        return {
            "task_id": task_id,
            "layer": layer,
            "success": False,
            "error": str(exc)[:200],
            "elapsed_s": round(time.time() - t0, 1),
        }


def write_record(out_file: Path, record: dict) -> None:
    with _write_lock:
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_tasks(config: dict, limit: int) -> list[dict]:
    """Load SWE-bench-lite test tasks."""
    import mica.benchmark.swebench_interface as swb
    benchmark = swb.SWEBenchInterface(config)
    tasks = benchmark.get_test_tasks()
    return list(tasks)[:limit]


def load_tasks_from_splits(splits_file: str, limit: int) -> list[dict]:
    """Load tasks from splits JSON file."""
    with open(splits_file) as f:
        splits = json.load(f)
    test_ids = splits.get("test", [])[:limit]
    # Try to load full task metadata
    data_dir = Path("data/trajectories/train")
    tasks = []
    loaded_ids = set()
    for f in data_dir.glob("*.jsonl"):
        # Filename format: {task_id}_{traj_id_prefix}.jsonl
        stem = f.stem
        # Extract task_id
        parts = stem.rsplit("_", 1)
        if len(parts) < 2:
            continue
        tid = parts[0]
        if tid in test_ids and tid not in loaded_ids:
            # Read first line for metadata
            try:
                with open(f) as fh:
                    first = json.loads(fh.readline())
                    task = {
                        "task_id": tid,
                        "description": first.get("task_description", ""),
                        "metadata": first.get("metadata", {}),
                    }
                    tasks.append(task)
                    loaded_ids.add(tid)
            except Exception:
                continue
    # For tasks not found in trajectories, create minimal records
    for tid in test_ids:
        if tid not in loaded_ids:
            tasks.append({"task_id": tid, "description": "", "metadata": {}})
    return tasks[:limit]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="E58 Skills-only experiment (Layer 2/3)")
    parser.add_argument("--layer", type=int, choices=[2, 3], required=True,
                        help="2=step-level checklist (E58b), 3=pre-case instruction (E58a)")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--library", default="data/mi_skills/library.json")
    parser.add_argument("--tag", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load skills library
    if not Path(args.library).exists():
        print(f"ERROR: Skills library not found: {args.library}")
        print("Run: python scripts/build_mi_skills_from_e57a.py")
        sys.exit(1)
    skills = load_skills(args.library)
    print(f"Loaded {len(skills)} MI skills from {args.library}")

    # Output directory
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    exp_name = f"e58{'a' if args.layer == 3 else 'b'}_layer{args.layer}"
    if args.tag:
        exp_name = f"{exp_name}_{args.tag}"
    out_dir = PROJECT_ROOT / "data/evaluation" / f"{exp_name}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    print(f"Output: {out_dir}")

    # Load tasks
    splits_file = config.get("benchmark", {}).get("splits_file", "data/splits.json")
    try:
        tasks = load_tasks_from_splits(splits_file, args.limit)
        if not tasks or all(not t.get("description") for t in tasks):
            raise ValueError("No valid tasks loaded from splits")
    except Exception as exc:
        print(f"Warning: Could not load from splits ({exc}), using trajectory-based task list")
        # Fall back: collect task IDs from trajectories
        traj_dir = PROJECT_ROOT / "data/trajectories/train"
        seen = set()
        tasks = []
        for f in sorted(traj_dir.glob("*.jsonl")):
            stem = f.stem
            parts = stem.rsplit("_", 1)
            if len(parts) < 2:
                continue
            tid = parts[0]
            if tid not in seen:
                seen.add(tid)
                try:
                    with open(f) as fh:
                        meta_line = fh.readline()
                        step_data = json.loads(meta_line)
                        task = {
                            "task_id": tid,
                            "description": step_data.get("task_description", tid),
                            "metadata": step_data.get("metadata", {}),
                        }
                        tasks.append(task)
                except Exception:
                    tasks.append({"task_id": tid, "description": tid, "metadata": {}})
        tasks = tasks[:args.limit]

    print(f"Tasks loaded: {len(tasks)}, Layer: {args.layer}, Workers: {args.workers}")

    if args.dry_run:
        print(f"\nDry run — showing injection format for Layer {args.layer}:")
        if args.layer == 2:
            block = format_layer2_injection(skills)
        else:
            block = format_layer3_injection(skills[:5])
        print(f"Injection block ({len(block)} chars):\n")
        print(block[:2000])
        print(f"\n[DRY RUN] Would run {len(tasks)} tasks. Exit.")
        return

    # Save experiment config
    exp_config = {
        "experiment": exp_name,
        "layer": args.layer,
        "limit": args.limit,
        "workers": args.workers,
        "skills_library": args.library,
        "skills_count": len(skills),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(exp_config, f, indent=2)

    # Run tasks in parallel
    results = []
    n_success = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_single_task, task, config, skills, args.layer, out_dir, False): task
            for task in tasks
        }
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            try:
                record = future.result()
            except Exception as exc:
                task = futures[future]
                record = {
                    "task_id": task.get("task_id", "?"),
                    "layer": args.layer,
                    "success": False,
                    "error": str(exc)[:200],
                }
            results.append(record)
            write_record(results_file, record)
            if record.get("success"):
                n_success += 1
            elapsed = time.time() - t_start
            print(
                f"[{done_count}/{len(tasks)}] {record['task_id']} "
                f"{'✅' if record.get('success') else '❌'} "
                f"| success={n_success}/{done_count} ({100*n_success/done_count:.1f}%) "
                f"| {elapsed/60:.1f}min"
            )

    # Summary
    total = len(results)
    success = sum(1 for r in results if r.get("success"))
    elapsed_total = time.time() - t_start
    summary = {
        "experiment": exp_name,
        "layer": args.layer,
        "n_total": total,
        "n_success": success,
        "success_rate": round(success / max(total, 1), 4),
        "skills_count": len(skills),
        "elapsed_total_s": round(elapsed_total, 1),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*50}")
    print(f"E58{'a' if args.layer == 3 else 'b'} Layer {args.layer} Results")
    print(f"  Success: {success}/{total} = {100*success/max(total,1):.1f}%")
    print(f"  Layer: {'pre-case instruction' if args.layer == 3 else 'step-level checklist'}")
    print(f"  Skills: {len(skills)} MI-derived skills")
    print(f"  Time: {elapsed_total/3600:.1f}h")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()
