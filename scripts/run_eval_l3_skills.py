"""run_eval_l3_skills.py — Layer 3 frozen pre-case experience injection.

Current L3 contract:
  - source: generalized experience produced from successful L1 CA-rewind cases;
  - timing: exactly once, before each case starts, in system instructions;
  - runtime: no semantic retrieval, step injection, or experience evolution;
  - safety: reject source/target case overlap in strict holdout mode.

Usage:
  uv run python scripts/run_eval_l3_skills.py --limit 100
  uv run python scripts/run_eval_l3_skills.py --task-file heldout_ids.json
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
os.environ.setdefault("MICA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

HOST_REPO_CACHE = "/tmp/swebench_repos"
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_write_lock = threading.Lock()


def _load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _prepare_workspace(task_id: str, base_commit: str, repo_url: str) -> str:
    import re
    repo_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", task_id)
    worktree_base = Path(HOST_REPO_CACHE) / f"task_{repo_slug}_l3"

    repo_name = task_id.split("__")[1].rsplit("-", 1)[0] if "__" in task_id else task_id
    cache_repo = Path(HOST_REPO_CACHE) / repo_name

    with _clone_locks[repo_name]:
        if not cache_repo.exists():
            subprocess.run(
                ["git", "clone", "--quiet", repo_url, str(cache_repo)],
                check=True, capture_output=True,
            )

    if worktree_base.exists():
        subprocess.run(["rm", "-rf", str(worktree_base)], check=True)

    subprocess.run(
        ["git", "-C", str(cache_repo), "worktree", "add",
         "--detach", str(worktree_base), base_commit],
        check=True, capture_output=True,
    )
    return str(worktree_base)


def _cleanup_workspace(workspace: str, task_id: str) -> None:
    repo_name = task_id.split("__")[1].rsplit("-", 1)[0] if "__" in task_id else task_id
    cache_repo = Path(HOST_REPO_CACHE) / repo_name
    try:
        subprocess.run(
            ["git", "-C", str(cache_repo), "worktree", "remove", "--force", workspace],
            capture_output=True,
        )
    except Exception:
        pass


class PreCaseInjector:
    """Inject one frozen L1-derived experience bundle before a case."""

    def __init__(self, library_path: str, max_chars: int = 4000):
        from mica.evaluation.three_layer_scheduler import L3ExperienceInjector
        self._injector = L3ExperienceInjector(
            library_path, max_chars=max_chars, strict_holdout=True,
        )

    def get_prefix_for_task(self, task_id: str) -> tuple[str, tuple[str, ...]]:
        bundle = self._injector.build_for_case(task_id)
        return bundle.instructions, bundle.experience_names


def run_one_task(
    task: dict,
    cfg: dict,
    step_injector,
    pre_case_injector: "PreCaseInjector",
    out_dir: Path,
    dry_run: bool = False,
) -> dict:
    from mica.evaluation.dual_agent_runner import DualAgentRunner, DualAgentConfig

    task_id = task["instance_id"]
    task_desc = task.get("problem_statement", "")[:1500]
    base_commit = task.get("base_commit", "")
    repo_url = task.get("repo", "")
    if repo_url and not repo_url.startswith("http"):
        repo_url = f"https://github.com/{repo_url}"

    t0 = time.time()
    workspace = None
    try:
        workspace = _prepare_workspace(task_id, base_commit, repo_url)
    except Exception as e:
        return {
            "task_id": task_id, "success": False,
            "error": f"workspace_setup_failed: {e}", "elapsed_s": time.time() - t0,
            "injection_count": 0, "pre_case_chars": 0,
        }

    # L3: frozen L1 experience is injected once before this case.
    pre_case_prefix, experience_names = (
        pre_case_injector.get_prefix_for_task(task_id) if not dry_run else ("", ())
    )

    dual_cfg = DualAgentConfig(
        act_config=cfg.get("llm", {}).get("act_agent", {}),
        critical_config=cfg.get("llm", {}).get("act_agent", {}),
        risk_threshold=0.60,
        max_interventions=0,        # L3 only: skills supervision, no safety rewind
        dry_run=dry_run,
        skill_step_injector=None,
    )
    runner = DualAgentRunner(dual_cfg)

    result = runner.run(
        task_id=task_id,
        task_description=task_desc,
        workspace=workspace,
        benchmark="swebench_lite",
        split="test",
        pre_case_prefix=pre_case_prefix,  # L3: pre-case injection
    )

    if workspace:
        _cleanup_workspace(workspace, task_id)

    record = {
        "task_id": task_id,
        "success": result.success,
        "total_steps": result.total_steps,
        "injection_count": 0,
        "injected_experiences": list(experience_names),
        "pre_case_chars": len(pre_case_prefix),
        "pre_case_prefix_snippet": pre_case_prefix[:200],
        "error": result.error,
        "elapsed_s": round(time.time() - t0, 1),
    }

    with _write_lock:
        with open(out_dir / "results.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    return record


def main():
    parser = argparse.ArgumentParser(description="Layer 3: frozen L1 experience pre-case injection")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pre-case-max-chars", type=int, default=4000,
                        help="Max chars for pre-case skill prefix in system prompt")
    parser.add_argument("--library", default="data/skills/library_meta_e57a.json")
    parser.add_argument("--task-file", default=None,
                        help="JSON file with list of task IDs to run (overrides --limit/--start)")
    parser.add_argument("--exp-tag", default="e58c_l3_combined")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = _load_config()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "data" / "evaluation" / f"{args.exp_tag}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").touch()

    lib_path = PROJECT_ROOT / args.library
    if not lib_path.exists():
        print(f"[error] library not found: {lib_path}")
        sys.exit(1)

    # Pre-case injector is stateless (no dedup needed per-task), can be shared
    pre_case_injector = PreCaseInjector(
        library_path=str(lib_path),
        max_chars=args.pre_case_max_chars,
    )

    print("[L3] Frozen L1 CA-rewind experience -> pre-case instructions only")
    print(f"  library      : {lib_path.name}")
    print(f"  pre-case max_chars: {args.pre_case_max_chars}")
    print(f"  limit        : {args.limit}  workers: {args.workers}")
    print(f"  output       : {out_dir}")

    from datasets import load_dataset
    dataset = load_dataset(
        "princeton-nlp/SWE-bench_Lite",
        split="test",
        trust_remote_code=True,
    )
    if args.task_file:
        task_ids = set(json.loads(Path(args.task_file).read_text()))
        tasks = [t for t in dataset if t["instance_id"] in task_ids]
        print(f"  tasks        : {len(tasks)} (from task-file {Path(args.task_file).name})")
    else:
        tasks = list(dataset)[args.start: args.start + args.limit]
        print(f"  tasks        : {len(tasks)} (start={args.start})")

    successes = 0
    total_step_injections = 0
    total_precase_chars = 0
    completed = 0

    if args.workers == 1:
        step_injector = None
        for task in tasks:
            rec = run_one_task(task, cfg, step_injector, pre_case_injector, out_dir, dry_run=args.dry_run)
            completed += 1
            if rec.get("success"):
                successes += 1
            total_step_injections += rec.get("injection_count", 0)
            total_precase_chars += rec.get("pre_case_chars", 0)
            rate = successes / completed * 100
            print(f"  [{completed}/{len(tasks)}] {task['instance_id']}: "
                  f"{'✅' if rec.get('success') else '❌'} "
                  f"step_inj={rec.get('injection_count',0)}  "
                  f"precase={rec.get('pre_case_chars',0)}chars  "
                  f"running={rate:.1f}%")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_one_task, task, cfg, None, pre_case_injector, out_dir, args.dry_run): task
                for task in tasks
            }
            for fut in as_completed(futures):
                task = futures[fut]
                rec = fut.result()
                completed += 1
                if rec.get("success"):
                    successes += 1
                total_step_injections += rec.get("injection_count", 0)
                total_precase_chars += rec.get("pre_case_chars", 0)
                rate = successes / completed * 100
                print(f"  [{completed}/{len(tasks)}] {task['instance_id']}: "
                      f"{'✅' if rec.get('success') else '❌'} "
                      f"step_inj={rec.get('injection_count',0)}  "
                      f"precase={rec.get('pre_case_chars',0)}chars  "
                      f"running={rate:.1f}%")

    print(f"\n{'='*60}")
    print(f"E58c Layer 3 完成")
    print(f"  成功: {successes}/{completed} = {successes/max(completed,1)*100:.1f}%")
    print(f"  总step注入次数: {total_step_injections}  平均: {total_step_injections/max(completed,1):.1f}/task")
    print(f"  平均pre-case chars: {total_precase_chars/max(completed,1):.0f}/task")
    print(f"  结果: {out_dir}/results.jsonl")


if __name__ == "__main__":
    main()
