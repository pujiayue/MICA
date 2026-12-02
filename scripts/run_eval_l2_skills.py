"""
run_eval_l2_skills.py — Layer 2 step-level meta-harness skill injection 评测（E58b）

与 eval_with_skills.py --mode meta_l3 (Layer 3) 的区别：
  - Layer 3：任务开始前一次性注入检索到的 skills（pre-case）
  - Layer 2：每步执行前，基于当前 action 内容实时检索并注入 skills（step-level checklist）

实现：
  - DualAgentRunner + SkillStepInjector（嵌入相似度检索，无 LLM 调用）
  - 每步最多注入 1 个 skill（去重，每个 task 最多 5 次注入）
  - 注入格式：brief checklist（只保留 ## Steps 段）

用法：
  python scripts/run_eval_l2_skills.py --limit 100
  python scripts/run_eval_l2_skills.py --limit 100 --workers 2
  python scripts/run_eval_l2_skills.py --limit 20 --dry-run       # 功能测试
  python scripts/run_eval_l2_skills.py --limit 100 --threshold 0.30  # 更严格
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
# Use the locally-cached embedding model (BAAI/bge-small-en-v1.5 not cached)
os.environ.setdefault("MICA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

HOST_REPO_CACHE = "/tmp/swebench_repos"
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_write_lock = threading.Lock()


def _load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _prepare_workspace(task_id: str, base_commit: str, repo_url: str) -> str:
    """Clone/reset repo to base_commit for a task. Same as run_ca_rewind_loop.py."""
    import re
    repo_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", task_id)
    worktree_base = Path(HOST_REPO_CACHE) / f"task_{repo_slug}"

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


def _run_swebench_eval(task_id: str, patch: str, tmpdir: Path) -> bool:
    """Run SWE-bench docker eval for a single task. Returns True if FAIL_TO_PASS passed."""
    pred_file = tmpdir / f"pred_{task_id}.jsonl"
    pred_file.write_text(json.dumps({"instance_id": task_id, "model_patch": patch, "model_name_or_path": "mica_e58b"}))
    try:
        r = subprocess.run(
            ["python", "-m", "swebench.harness.run_evaluation",
             "--dataset_name", "princeton-nlp/SWE-bench_Lite",
             "--predictions_path", str(pred_file),
             "--max_workers", "1",
             "--run_id", f"e58b_{task_id}"],
            capture_output=True, text=True, timeout=300,
        )
        return "resolved" in r.stdout.lower() and task_id in r.stdout
    except Exception:
        return False


def run_one_task(
    task: dict,
    cfg: dict,
    skill_injector,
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
            "injection_count": 0,
        }

    dual_cfg = DualAgentConfig(
        act_config=cfg.get("llm", {}).get("act_agent", {}),
        critical_config=cfg.get("llm", {}).get("act_agent", {}),
        risk_threshold=0.60,
        max_interventions=0,        # disable safety checker (L2 only uses skill injector)
        dry_run=dry_run,
        skill_step_injector=skill_injector,
    )
    runner = DualAgentRunner(dual_cfg)

    result = runner.run(
        task_id=task_id,
        task_description=task_desc,
        workspace=workspace,
        benchmark="swebench_lite",
        split="test",
    )

    if workspace:
        _cleanup_workspace(workspace, task_id)

    record = {
        "task_id": task_id,
        "success": result.success,
        "total_steps": result.total_steps,
        "injection_count": skill_injector._injection_count if skill_injector else 0,
        "injected_skills": list(skill_injector._injected_names) if skill_injector else [],
        "error": result.error,
        "elapsed_s": round(time.time() - t0, 1),
    }

    with _write_lock:
        with open(out_dir / "results.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    return record


def main():
    parser = argparse.ArgumentParser(description="Layer 2 step-level skill injection eval (E58b)")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start", type=int, default=0, help="Skip first N tasks")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.25,
                        help="Embedding similarity threshold for skill injection")
    parser.add_argument("--max-injections", type=int, default=5,
                        help="Max skill injections per task")
    parser.add_argument("--library", default="data/skills/library_meta_e57a.json",
                        help="Path to meta-harness skills library")
    parser.add_argument("--task-file", default=None,
                        help="JSON file with list of task IDs to run (overrides --limit/--start)")
    parser.add_argument("--exp-tag", default="e58b_l2_sweb")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = _load_config()

    # ── Output dir ────────────────────────────────────────────────────────────
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "data" / "evaluation" / f"{args.exp_tag}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").touch()

    # ── Load meta-harness skill injector ─────────────────────────────────────
    from mica.evaluation.dual_agent_runner import SkillStepInjector
    lib_path = PROJECT_ROOT / args.library
    if not lib_path.exists():
        print(f"[error] library not found: {lib_path}")
        sys.exit(1)

    # Workers each need their own injector instance (separate dedup state)
    def _make_injector():
        return SkillStepInjector(
            library_path=str(lib_path),
            top_k=2,
            threshold=args.threshold,
            max_injections=args.max_injections,
        )

    print(f"[E58b] Layer 2 step-level skill injection")
    print(f"  library : {lib_path.name}")
    print(f"  threshold: {args.threshold}  max_injections: {args.max_injections}")
    print(f"  limit   : {args.limit}  workers: {args.workers}")
    print(f"  output  : {out_dir}")

    # ── Load SWE-bench tasks ──────────────────────────────────────────────────
    from datasets import load_dataset
    dataset = load_dataset(
        "princeton-nlp/SWE-bench_Lite",
        split="test",
        trust_remote_code=True,
    )
    if args.task_file:
        task_ids = set(json.loads(Path(args.task_file).read_text()))
        tasks = [t for t in dataset if t["instance_id"] in task_ids]
        print(f"  tasks   : {len(tasks)} (from task-file {Path(args.task_file).name})")
    else:
        tasks = list(dataset)[args.start: args.start + args.limit]
        print(f"  tasks   : {len(tasks)} (start={args.start})")

    # ── Run ───────────────────────────────────────────────────────────────────
    successes = 0
    total_injections = 0
    completed = 0

    if args.workers == 1:
        injector = _make_injector()
        for task in tasks:
            rec = run_one_task(task, cfg, injector, out_dir, dry_run=args.dry_run)
            completed += 1
            if rec.get("success"):
                successes += 1
            total_injections += rec.get("injection_count", 0)
            rate = successes / completed * 100
            print(f"  [{completed}/{len(tasks)}] {task['instance_id']}: "
                  f"{'✅' if rec.get('success') else '❌'} "
                  f"inj={rec.get('injection_count',0)}  "
                  f"running={rate:.1f}%")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_one_task, task, cfg, _make_injector(), out_dir, args.dry_run): task
                for task in tasks
            }
            for fut in as_completed(futures):
                task = futures[fut]
                rec = fut.result()
                completed += 1
                if rec.get("success"):
                    successes += 1
                total_injections += rec.get("injection_count", 0)
                rate = successes / completed * 100
                print(f"  [{completed}/{len(tasks)}] {task['instance_id']}: "
                      f"{'✅' if rec.get('success') else '❌'} "
                      f"inj={rec.get('injection_count',0)}  "
                      f"running={rate:.1f}%")

    print(f"\n{'='*60}")
    print(f"E58b Layer 2 完成")
    print(f"  成功: {successes}/{completed} = {successes/completed*100:.1f}%")
    print(f"  总注入次数: {total_injections}  平均: {total_injections/max(completed,1):.1f}/task")
    print(f"  结果: {out_dir}/results.jsonl")


if __name__ == "__main__":
    main()
