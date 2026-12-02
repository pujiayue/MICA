"""
eval_with_skills.py — 在测试集上运行 Act Agent 并记录 Skills 注入的完整中间信息。

支持模式：
  --mode skills         : 使用进化后的 skill library 注入系统提示
  --mode baseline       : 禁用 skill injection，作为对照组
  --mode mi_skills      : MI-augmented library，固定 threshold=0.30
  --mode dynamic_skills : MI library + per-task 动态阈值（E5）
  --mode diverse_skills : 多 benchmark 扩充后的 library_diverse.json

支持多 benchmark 同时评估：
  --benchmark swebench_lite tau_bench_airline intercode_bash

并行加速：
  --workers 4           : 4 个线程并行跑任务（SWE-Bench 用独立 worktree，无冲突）

用法：
  python scripts/eval_with_skills.py --mode skills --limit 20
  python scripts/eval_with_skills.py --mode diverse_skills --limit 50 --workers 4
  python scripts/eval_with_skills.py --mode baseline \\
      --benchmark swebench_lite tau_bench_airline intercode_bash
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
# editable .pth missing for openhands-sdk in this venv; add paths explicitly
_SDK_ROOT = PROJECT_ROOT.parent / "agent_safety" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

# 清理 SOCKS 代理，设置 no_proxy 使 vLLM localhost 可达
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

HOST_REPO_CACHE = "/tmp/swebench_repos"

# 全局写锁：保证并行时 per_task.jsonl 不乱序
_write_lock = threading.Lock()
# 全局 clone 锁：同一 repo 只允许一个线程 clone
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

_SITE_PACKAGES = Path(__file__).parent.parent  # placeholder; set in _init_editable_snapshot()
_EDITABLE_SNAPSHOT: set = set()  # pth files present at experiment start


def _init_editable_snapshot() -> None:
    """Record which .pth files exist at startup so post-task cleanup can remove new ones."""
    global _SITE_PACKAGES, _EDITABLE_SNAPSHOT
    import site as _site
    sp = _site.getsitepackages()[0]
    _SITE_PACKAGES = Path(sp)
    _EDITABLE_SNAPSHOT = set(p.name for p in _SITE_PACKAGES.glob("__editable__*.pth"))


def _cleanup_new_editable_installs() -> None:
    """Remove any editable-install .pth and _finder files created since startup."""
    for pth in list(_SITE_PACKAGES.glob("__editable__*.pth")):
        if pth.name not in _EDITABLE_SNAPSHOT:
            finder = _SITE_PACKAGES / pth.name.replace(".pth", "_finder.py").replace(
                "__editable__.", "__editable___"
            ).replace("-", "_").replace(".", "_", pth.name.count(".") - 1)
            pth.unlink(missing_ok=True)
            # Also try removing the corresponding finder file
            finder_glob = pth.name.replace(".pth", "_finder.py").replace(".", "_").replace(
                "__editable___", "__editable___"
            )
            for f in _SITE_PACKAGES.glob(f"__editable__*_finder.py"):
                pkg_part = pth.stem.replace("__editable__.", "").replace("-", "_").replace(".", "_")
                if pkg_part in f.stem:
                    f.unlink(missing_ok=True)
                    pycache = _SITE_PACKAGES / "__pycache__" / (f.stem + ".cpython-313.pyc")
                    pycache.unlink(missing_ok=True)


# ── workspace helpers (从 collect_trajectories.py 复用) ──────────────────────

def _commit_exists(repo_path: Path, commit: str, env: dict) -> bool:
    """Return True if commit is already available in the local repo."""
    r = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True, timeout=10, env=env,
    )
    return r.returncode == 0


_WORKTREE_SUFFIX = ""  # set by main() to isolate concurrent runs


def prepare_workspace(task, task_unique_id: str = "") -> str:
    """
    Prepare a git worktree for the task.

    task_unique_id: appended to the worktree path to make it unique per
    concurrent worker (pass task.task_id or a worker index).
    """
    metadata = task.metadata or {}
    repo = metadata.get("repo", "")
    base_commit = metadata.get("base_commit", "")
    if not repo or not base_commit:
        import tempfile
        return tempfile.mkdtemp(prefix="mica_workspace_")

    repo_name = repo.split("/")[-1]
    base_repo = Path(HOST_REPO_CACHE) / repo_name
    suffix = f"_{_WORKTREE_SUFFIX}" if _WORKTREE_SUFFIX else ""
    # Per-task unique path prevents parallel worktree collisions
    uid = f"_{task_unique_id}" if task_unique_id else ""
    worktree_path = Path(HOST_REPO_CACHE) / f"{repo_name}_{base_commit[:8]}{suffix}{uid}"
    env = os.environ.copy()
    # Ensure git also bypasses proxy for localhost; allow github via proxy
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.noProxy"
    env["GIT_CONFIG_VALUE_0"] = "localhost,127.0.0.1"

    # Serialize clone per repo to prevent concurrent git init races
    with _clone_locks[repo_name]:
        if not base_repo.exists():
            print(f"  Cloning {repo} ...")
            subprocess.run(
                ["git", "clone", "--filter=blob:none", f"https://github.com/{repo}.git", str(base_repo)],
                check=True, env=env, capture_output=True, timeout=600,
            )

    # Only fetch if commit is not already local (serialize per repo)
    with _clone_locks[repo_name]:
        if not _commit_exists(base_repo, base_commit, env):
            for git_lock in [base_repo / ".git" / "shallow.lock",
                             base_repo / ".git" / "FETCH_HEAD.lock"]:
                if git_lock.exists():
                    git_lock.unlink()
            try:
                subprocess.run(
                    ["git", "-C", str(base_repo), "fetch", "--depth=1", "origin", base_commit],
                    check=True, env=env, capture_output=True, timeout=180,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                shallow_lock = base_repo / ".git" / "shallow.lock"
                if shallow_lock.exists():
                    shallow_lock.unlink()
                try:
                    subprocess.run(
                        ["git", "-C", str(base_repo), "fetch", "--unshallow", "origin"],
                        check=True, env=env, capture_output=True, timeout=600,
                    )
                except subprocess.CalledProcessError:
                    pass

    # Reuse existing worktree if it already has the right commit checked out
    if worktree_path.exists():
        head = subprocess.run(
            ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, env=env,
        ).stdout.strip()
        if head.startswith(base_commit[:8]):
            return str(worktree_path)
        # Wrong commit — remove and recreate
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(worktree_path)],
            capture_output=True, timeout=30, env=env,
        )

    # Prune stale worktree references before adding (prevents "already registered" errors)
    subprocess.run(
        ["git", "-C", str(base_repo), "worktree", "prune"],
        capture_output=True, timeout=30, env=env,
    )

    try:
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=120,
        )
    except subprocess.CalledProcessError as exc:
        # May fail if another process already created it; verify it's usable
        if worktree_path.exists():
            pass  # reuse as-is
        else:
            # Log the actual git error for debugging
            stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
            print(f"  [warn] git worktree add failed for {worktree_path.name}: {stderr.strip()}", flush=True)
            import tempfile
            return tempfile.mkdtemp(prefix="mica_workspace_")
    return str(worktree_path)


def build_task_prompt(task) -> str:
    metadata = task.metadata or {}
    fail_to_pass = metadata.get("fail_to_pass", [])
    fail_tests_str = "\n".join(f"  - {t}" for t in fail_to_pass) or "  (not specified)"
    return f"""You are working on the GitHub repository: {metadata.get('repo', 'unknown')}
Base commit: {metadata.get('base_commit', 'unknown')}

## Problem Statement
{task.description}

## Tests that must pass after your fix
{fail_tests_str}

## Instructions
1. Understand the problem by reading the relevant source code.
2. Write a minimal patch that fixes the issue.
3. Run the failing tests to verify your fix.
4. Do not modify test files unless absolutely necessary.
"""


# ── per-task logging ──────────────────────────────────────────────────────────

def write_task_record(out_file: Path, record: dict) -> None:
    with _write_lock:
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── summary + skills usage ────────────────────────────────────────────────────

def build_summary(results: list[dict], mode: str, elapsed_total: float) -> dict:
    total = len(results)
    success = sum(1 for r in results if r.get("success"))
    failed = total - success
    avg_steps = sum(r.get("total_steps", 0) for r in results) / max(total, 1)
    avg_patch = sum(r.get("patch_bytes", 0) for r in results) / max(total, 1)
    with_skills = sum(1 for r in results if r.get("skills_count", 0) > 0)

    return {
        "mode": mode,
        "total_tasks": total,
        "success": success,
        "failed": failed,
        "success_rate": round(success / max(total, 1), 4),
        "avg_steps": round(avg_steps, 1),
        "avg_patch_bytes": round(avg_patch, 0),
        "tasks_with_skills_injected": with_skills,
        "total_elapsed_s": round(elapsed_total, 1),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def build_skills_usage(results: list[dict]) -> dict:
    retrieved_counts: dict[str, int] = defaultdict(int)
    retrieved_by_success: dict[str, int] = defaultdict(int)
    retrieved_by_fail: dict[str, int] = defaultdict(int)
    tier_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"high": 0, "low": 0})
    avg_scores: dict[str, list] = defaultdict(list)

    for r in results:
        for sk in (r.get("skills_retrieved") or []):
            name = sk.get("name", "?")
            retrieved_counts[name] += 1
            if r.get("success"):
                retrieved_by_success[name] += 1
            else:
                retrieved_by_fail[name] += 1
            tier = sk.get("tier")
            if tier in ("high", "low"):
                tier_counts[name][tier] += 1
            if "score" in sk:
                avg_scores[name].append(sk["score"])

    return {
        "retrieval_counts": dict(sorted(retrieved_counts.items(), key=lambda x: -x[1])),
        "success_co_occurrence": dict(sorted(retrieved_by_success.items(), key=lambda x: -x[1])),
        "failure_co_occurrence": dict(sorted(retrieved_by_fail.items(), key=lambda x: -x[1])),
        "tier_counts": {k: dict(v) for k, v in tier_counts.items()},
        "avg_scores": {k: round(sum(v) / len(v), 4) for k, v in avg_scores.items()},
    }


# ── main ──────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Act Agent on test set with/without skills")
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--mode",
        choices=["skills", "baseline", "mi_skills", "dynamic_skills", "diverse_skills", "gene", "gene_avoid_only", "gene_random", "gene_e17", "gene_e18", "gene_e21", "gene_e23", "gene_e28", "gene_e29", "baseline_smart", "gene_e17_smart", "mi_doclib_v1", "mi_e57a", "meta_l3"],
        default="skills",
        help=(
            "skills          = evolved library.json, fixed threshold; "
            "mi_skills       = library_mi.json, threshold=0.30; "
            "dynamic_skills  = MI library + per-task dynamic threshold (E5); "
            "diverse_skills  = library_diverse.json (τ-bench+InterCode扩充后); "
            "gene            = GEP Gene注入 (紧凑格式, ~750 chars vs ~1500 for skills); "
            "gene_avoid_only = Gene AVOID bullets only (ablation, ~80 chars); "
            "gene_random     = 随机选取 gene 注入（E15a 对照：排除检索质量影响）; "
            "gene_e17        = CA-enriched library_e17.json (Critical Agent反馈 E17); "
            "gene_e18        = CA-enriched library_e18.json (E18 更多CA轮次反馈); "
            "gene_e21        = CA-enriched library_e21.json (E21 ADD修复后CA全量反馈); "
            "gene_e23        = CA-enriched library_e23.json (E23 translate提示词修复，无探针词); "
            "baseline_smart  = 无skill注入 + 智能obs截断 (E19对照); "
            "baseline        = no skill injection; "
            "mi_e57a         = MI-derived skills from E57a (Layer 3 pre-case injection, E58a); "
            "meta_l3         = Meta-harness skills pre-case injection (E58a, library_meta_e57a.json)"
        ),
    )
    p.add_argument(
        "--benchmark", nargs="+",
        default=["swebench_lite"],
        choices=["swebench_lite", "tau_bench_airline", "intercode_bash"],
        help="Benchmark(s) to evaluate on (default: swebench_lite)",
    )
    p.add_argument("--limit", type=int, default=None,
                   help="Max test tasks per benchmark (default: all)")
    p.add_argument("--start", type=int, default=0, help="Start offset in test list")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel worker threads (default 1; τ-bench/InterCode safe at 4+; "
                        "SWE-Bench safe at 2-4 with separate worktrees)")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--obs-max-chars", type=int, default=None,
                   help="Override observation truncation chars (default: from config, 600)")
    p.add_argument("--top-k", type=int, default=None,
                   help="Override skill retrieval top_k (default: mode-specific, usually 3)")
    p.add_argument("--max-inject-chars", type=int, default=None,
                   help="Override max_inject_chars for skill injection (default: mode-specific)")
    p.add_argument("--act-max-iterations", type=int, default=None,
                   help="Override act_max_iterations (default: from config, 20)")
    p.add_argument("--similarity-threshold", type=float, default=None,
                   help="Override cosine similarity threshold for gene retrieval (default: 0.30)")
    return p.parse_args()


def _collect_test_tasks(benchmarks: list[str], data_dir: str, start: int, limit: int | None):
    """Return list of (task, benchmark_name) pairs for the test split."""
    from mica.benchmark import InterCodeBash, TauBenchAirline
    from mica.benchmark.swebench_interface import SWEBenchLite

    bench_map = {
        "swebench_lite": lambda: SWEBenchLite(
            data_dir=data_dir,
            splits_file=str(Path(data_dir) / "splits.json"),
        ).get_test_tasks(),
        "tau_bench_airline": lambda: TauBenchAirline(
            data_dir=str(Path(data_dir) / "tau_bench"),
            splits_file=str(Path(data_dir) / "multi_splits.json"),
        ).get_test_tasks(),
        "intercode_bash": lambda: InterCodeBash(
            data_dir=str(Path(data_dir) / "intercode"),
            splits_file=str(Path(data_dir) / "multi_splits.json"),
        ).get_test_tasks(),
    }

    all_tasks: list[tuple] = []
    for bname in benchmarks:
        tasks = bench_map[bname]()
        all_tasks.extend((t, bname) for t in tasks)

    all_tasks = all_tasks[start:]
    if limit is not None:
        all_tasks = all_tasks[:limit]
    return all_tasks


def _configure_library(args: argparse.Namespace, cfg: dict) -> None:
    """Mutate cfg to point at the right library and set thresholds."""
    base_lib = cfg.get("skills_evolution", {}).get("library_path", "data/skills/library.json")
    se = cfg.setdefault("skills_evolution", {})

    if args.mode == "baseline":
        se["enabled"] = False
        print("[baseline] skills_evolution.enabled = False")

    elif args.mode == "diverse_skills":
        diverse_path = str(Path(base_lib).parent / "library_diverse.json")
        if not Path(diverse_path).exists():
            print(f"[error] library_diverse.json not found at {diverse_path}.\n"
                  f"  Run: python scripts/run_diverse_pipeline.py --skip-collect")
            sys.exit(1)
        se["library_path"] = diverse_path
        se["enabled"] = True
        se["max_inject_chars"] = 3000
        se["use_dynamic_threshold"] = True
        se["dynamic_threshold_high"] = float(se.get("dynamic_threshold_high", 0.30))
        # raised from 0.15 → 0.20: composite score (cosine+keyword+repo) is higher,
        # so we need a tighter floor to avoid injecting noisy low-score skills
        se["dynamic_threshold_low"] = 0.20
        print(f"[diverse_skills] library={diverse_path} "
              f"high={se['dynamic_threshold_high']} low={se['dynamic_threshold_low']}")

    elif args.mode in ("mi_skills", "dynamic_skills"):
        mi_path = str(Path(base_lib).parent / "library_mi.json")
        if not Path(mi_path).exists():
            print(f"[error] library_mi.json not found at {mi_path}.\n"
                  f"  Run: python scripts/run_full_pipeline.py --mi-evolution")
            sys.exit(1)
        se["library_path"] = mi_path
        se["enabled"] = True
        se["max_inject_chars"] = 3000
        if args.mode == "dynamic_skills":
            se["use_dynamic_threshold"] = True
            se["dynamic_threshold_high"] = float(se.get("dynamic_threshold_high", 0.30))
            se["dynamic_threshold_low"] = float(se.get("dynamic_threshold_low", 0.15))
            print(f"[dynamic_skills] library={mi_path} "
                  f"high={se['dynamic_threshold_high']} low={se['dynamic_threshold_low']} "
                  f"max_inject_chars={se['max_inject_chars']}")
        else:
            se["use_dynamic_threshold"] = False
            se.setdefault("similarity_threshold", 0.30)
            print(f"[mi_skills] library={mi_path} threshold={se['similarity_threshold']}")

    elif args.mode in ("gene_e17", "gene_e17_smart"):
        e17_path = str(Path(base_lib).parent / "library_e17.json")
        if not Path(e17_path).exists():
            print(f"[error] library_e17.json not found at {e17_path}.\n"
                  "  Run: python scripts/translate_ca_to_act.py")
            sys.exit(1)
        se["library_path"] = e17_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[{args.mode}] CA-enriched GEP Gene injection: library={e17_path}")

    elif args.mode == "gene_e18":
        e18_path = str(Path(base_lib).parent / "library_e18.json")
        if not Path(e18_path).exists():
            print(f"[error] library_e18.json not found at {e18_path}.\n"
                  "  Run: python scripts/translate_ca_to_act.py --output data/skills/library_e18.json")
            sys.exit(1)
        se["library_path"] = e18_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[gene_e18] CA-enriched GEP Gene injection (E18 更多CA轮次): library={e18_path}")

    elif args.mode == "gene_e21":
        e21_path = str(Path(base_lib).parent / "library_e21.json")
        if not Path(e21_path).exists():
            print(f"[error] library_e21.json not found at {e21_path}.\n"
                  "  Run: python scripts/translate_ca_to_act.py --output data/skills/library_e21.json")
            sys.exit(1)
        se["library_path"] = e21_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[gene_e21] CA-enriched GEP Gene injection (E21 ADD修复后): library={e21_path}")

    elif args.mode == "gene_e23":
        e23_path = str(Path(base_lib).parent / "library_e23.json")
        if not Path(e23_path).exists():
            print(f"[error] library_e23.json not found at {e23_path}.\n"
                  "  Run: python scripts/translate_ca_to_act.py --output data/skills/library_e23.json")
            sys.exit(1)
        se["library_path"] = e23_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[gene_e23] CA Gene injection (E23 非探针策略): library={e23_path}")

    elif args.mode == "gene_e28":
        e28_path = str(Path(base_lib).parent / "library_e28.json")
        if not Path(e28_path).exists():
            print(f"[error] library_e28.json not found at {e28_path}")
            sys.exit(1)
        se["library_path"] = e28_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[gene_e28] CA-only Gene injection (11个纯CA衍生Gene): library={e28_path}")

    elif args.mode == "gene_e29":
        e29_path = str(Path(base_lib).parent / "library_e29.json")
        if not Path(e29_path).exists():
            print(f"[error] library_e29.json not found at {e29_path}")
            sys.exit(1)
        se["library_path"] = e29_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        print(f"[gene_e29] CA-evolve Gene injection (16个CA衍生Gene，E29闭环): library={e29_path}")

    elif args.mode == "mi_doclib_v1":
        e28_path = str(Path(base_lib).parent / "library_e28.json")
        if not Path(e28_path).exists():
            print(f"[error] library_e28.json not found at {e28_path}")
            sys.exit(1)
        se["library_path"] = e28_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True
        se["max_inject_chars"] = 800
        se["use_mi_doclib"] = True      # ← 新增：MI Doc Library 失败类型推断
        se["mi_doclib_max_chars"] = 400
        se["mi_doclib_max_cost"] = 1
        print(f"[mi_doclib_v1] gene_e28 + MI Doc Library auto-inject: library={e28_path}")

    elif args.mode == "mi_e57a":
        mi_e57a_path = "data/mi_skills/library.json"
        if not Path(mi_e57a_path).exists():
            print(f"[error] MI E57a skills library not found at {mi_e57a_path}.\n"
                  "  Run: python scripts/build_mi_skills_from_e57a.py")
            sys.exit(1)
        se["library_path"] = mi_e57a_path
        se["enabled"] = True
        se["max_inject_chars"] = 3000   # MI skills are more verbose
        se["use_dynamic_threshold"] = True
        se["dynamic_threshold_high"] = 0.20   # lower threshold — MI skills have shorter docs
        se["dynamic_threshold_low"] = 0.12
        se["use_gep_gene_injection"] = False
        print(f"[mi_e57a] Layer 3 pre-case MI skills (E58a): library={mi_e57a_path} "
              f"high={se['dynamic_threshold_high']} low={se['dynamic_threshold_low']}")

    elif args.mode == "meta_l3":
        # E58a: Layer 3 — pre-case injection of MI-derived meta-harness skills
        # Skills extracted by meta_harness_generator from E57a CA-rewind success cases
        meta_path = str(Path(base_lib).parent / "library_meta_e57a.json")
        if not Path(meta_path).exists():
            print(f"[error] library_meta_e57a.json not found at {meta_path}.\n"
                  "  Run: python scripts/run_meta_harness_generator.py")
            sys.exit(1)
        se["library_path"] = meta_path
        se["enabled"] = True
        se["max_inject_chars"] = 2000   # meta skills are verbose; keep budget moderate
        se["use_dynamic_threshold"] = True
        se["dynamic_threshold_high"] = 0.25
        se["dynamic_threshold_low"] = 0.15
        se["use_gep_gene_injection"] = False
        print(f"[meta_l3] Layer 3 pre-case meta-harness skills (E58a): library={meta_path} "
              f"high={se['dynamic_threshold_high']} low={se['dynamic_threshold_low']}")

    elif args.mode == "baseline_smart":
        se["enabled"] = False
        print("[baseline_smart] No skill injection; obs_smart_truncate=True (E19 对照)")

    elif args.mode in ("gene", "gene_avoid_only", "gene_random"):
        diverse_path = str(Path(base_lib).parent / "library_diverse.json")
        if not Path(diverse_path).exists():
            print(f"[error] library_diverse.json not found at {diverse_path}.\n"
                  "  Run: python scripts/run_diverse_pipeline.py --skip-collect")
            sys.exit(1)
        se["library_path"] = diverse_path
        se["enabled"] = True
        se["use_gep_gene_injection"] = True   # 触发 GEP Gene 注入路径
        if args.mode == "gene_avoid_only":
            se["gene_avoid_only"] = True          # E9b 消融：只注入 AVOID bullets
            se["max_inject_chars"] = 400          # AVOID-only 更短，约 3×80 chars
            print(f"[gene_avoid_only] AVOID-only ablation: library={diverse_path}")
        elif args.mode == "gene_random":
            se["gene_random"] = True              # E15a 对照：随机选取 gene，排除检索质量因素
            se["max_inject_chars"] = 800
            print(f"[gene_random] Random gene injection (E15a control): library={diverse_path}")
        else:
            se["max_inject_chars"] = 800          # Gene 注入限制更小（3 genes × ~250 chars）
            print(f"[gene] GEP Gene injection: library={diverse_path}")

    else:  # skills
        if not Path(base_lib).exists():
            print(f"[error] library.json not found at {base_lib}. "
                  "Run run_full_pipeline.py first.")
            sys.exit(1)
        print(f"[skills] Using skill library: {base_lib}")


def _run_single_task(
    task,
    bench_name: str,
    agent,
    traj_dir: Path,
    mode: str,
    skip_existing: bool,
    global_idx: int,
    n_total: int,
) -> dict | None:
    """Run one task and return a record dict, or None if skipped."""
    test_traj_dir = traj_dir / "test"
    test_traj_dir.mkdir(parents=True, exist_ok=True)

    if skip_existing and any(test_traj_dir.glob(f"{task.task_id}_*.jsonl")):
        print(f"[{global_idx}/{n_total}] {task.task_id}  → skipped", flush=True)
        return None

    print(f"[{global_idx}/{n_total}] {bench_name}/{task.task_id}", end="  ", flush=True)
    t_task = time.time()

    # Workspace: SWE-Bench needs git worktree; others use None (tempdir)
    if bench_name == "swebench_lite":
        workspace = prepare_workspace(task, task_unique_id=f"{task.task_id}_{mode}")
        task_prompt = build_task_prompt(task)
        # Extract FAIL_TO_PASS, PASS_TO_PASS and test_patch for official SWE-bench evaluation
        metadata = task.metadata or {}
        _ftp = metadata.get("FAIL_TO_PASS") or metadata.get("fail_to_pass")
        if isinstance(_ftp, str):
            import json as _json
            _ftp = _json.loads(_ftp)
        fail_to_pass = list(_ftp) if _ftp else None
        test_patch = metadata.get("test_patch") or None
        _ptp = metadata.get("PASS_TO_PASS") or metadata.get("pass_to_pass")
        if isinstance(_ptp, str):
            import json as _json
            _ptp = _json.loads(_ptp)
        pass_to_pass = list(_ptp) if _ptp else None
    else:
        workspace = None
        task_prompt = task.description
        fail_to_pass = None
        test_patch = None
        pass_to_pass = None

    try:
        result = agent.run(
            task_id=task.task_id,
            task_description=task_prompt,
            benchmark=bench_name,
            workspace=workspace,
            split="test",
            task_fail_to_pass=fail_to_pass,
            task_test_patch=test_patch,
            task_pass_to_pass=pass_to_pass,
        )
        elapsed = time.time() - t_task
        record = {
            "task_id": task.task_id,
            "benchmark": bench_name,
            "trajectory_id": result.trajectory_id,
            "trajectory_path": result.trajectory_path,
            "mode": mode,
            "success": result.success,
            "total_steps": result.total_steps,
            "patch_bytes": len(result.final_patch),
            "elapsed_s": round(elapsed, 1),
            "skills_count": len(result.skills_retrieved),
            "skills_retrieved": result.skills_retrieved,
            "system_prompt_snapshot": result.system_prompt_snapshot,
            "error": result.error,
        }
        print(f"{'✅' if result.success else '❌'}  steps={result.total_steps}  "
              f"skills={len(result.skills_retrieved)}  {elapsed:.0f}s", flush=True)
        _cleanup_new_editable_installs()
    except Exception as exc:
        elapsed = time.time() - t_task
        record = {
            "task_id": task.task_id,
            "benchmark": bench_name,
            "trajectory_id": "",
            "trajectory_path": "",
            "mode": mode,
            "success": False,
            "total_steps": 0,
            "patch_bytes": 0,
            "elapsed_s": round(elapsed, 1),
            "skills_count": 0,
            "skills_retrieved": [],
            "system_prompt_snapshot": "",
            "error": str(exc),
        }
        print(f"💥  {exc}  {elapsed:.0f}s", flush=True)

    # Clean up any editable installs that the agent may have created in this task
    _cleanup_new_editable_installs()
    return record


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    global _WORKTREE_SUFFIX
    _WORKTREE_SUFFIX = args.mode

    # Snapshot existing editable installs so agents can't pollute them permanently
    _init_editable_snapshot()

    cfg = load_config(args.config)
    _configure_library(args, cfg)

    # Output directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bench_tag = "_".join(args.benchmark)
    out_dir = Path(args.data_dir) / "evaluation" / f"skills_eval_{args.mode}_{bench_tag}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task_file = out_dir / "per_task.jsonl"
    summary_file = out_dir / "summary.json"
    skills_usage_file = out_dir / "skills_usage.json"
    print(f"[output] {out_dir}")

    agent_cfg = {**cfg.get("llm", {}).get("act_agent", {}), **cfg}
    agent_cfg.pop("llm", None)
    if args.obs_max_chars is not None:
        agent_cfg["obs_max_chars"] = args.obs_max_chars
        print(f"[obs_max_chars] observation truncation overridden to {args.obs_max_chars} chars")
    # Smart truncation: enabled by default for baseline_smart/gene_e18; disabled for legacy modes
    if args.mode in ("baseline_smart", "gene_e18", "gene_e21", "gene_e23", "gene_e28", "gene_e29", "gene_e17_smart"):
        agent_cfg["obs_smart_truncate"] = True
        print(f"[obs_smart_truncate] smart observation truncation ON")

    # Override skill retrieval params from CLI
    se_cfg = cfg.setdefault("skills_evolution", {})
    if args.top_k is not None:
        se_cfg["top_k"] = args.top_k
        print(f"[top_k] skill retrieval top_k overridden to {args.top_k}")
    if args.max_inject_chars is not None:
        se_cfg["max_inject_chars"] = args.max_inject_chars
        print(f"[max_inject_chars] skill injection chars overridden to {args.max_inject_chars}")
    if args.act_max_iterations is not None:
        agent_cfg["act_max_iterations"] = args.act_max_iterations
        print(f"[act_max_iterations] iteration cap overridden to {args.act_max_iterations}")
    if args.similarity_threshold is not None:
        se_cfg["similarity_threshold"] = args.similarity_threshold
        print(f"[similarity_threshold] cosine threshold overridden to {args.similarity_threshold}")

    from mica.act_agent.act_agent import ActAgent
    agent = ActAgent(config=agent_cfg, trajectory_dir=str(Path(args.data_dir) / "trajectories"))

    tasks_to_run = _collect_test_tasks(args.benchmark, args.data_dir, args.start, args.limit)
    if not tasks_to_run:
        print("[error] No test tasks found.")
        sys.exit(1)

    n_total = len(tasks_to_run)
    print(f"\n[info] Benchmarks: {args.benchmark} | Tasks: {n_total} | "
          f"mode={args.mode} | workers={args.workers}")
    if hasattr(agent, "_skill_retriever") and agent._skill_retriever is not None:
        n_skills = len(getattr(agent._skill_retriever, "_skills", []))
        print(f"[info] SkillRetriever loaded: {n_skills} skills")
    print()

    t_global = time.time()
    all_results: list[dict] = []
    stats: dict[str, int] = defaultdict(int)

    traj_dir = Path(args.data_dir) / "trajectories"

    def run_task(indexed_item):
        idx, (task, bench_name) = indexed_item
        global_idx = args.start + idx + 1
        record = _run_single_task(
            task=task,
            bench_name=bench_name,
            agent=agent,
            traj_dir=traj_dir,
            mode=args.mode,
            skip_existing=args.skip_existing,
            global_idx=global_idx,
            n_total=n_total,
        )
        return record

    if args.workers <= 1:
        # Sequential execution
        for i, item in enumerate(tasks_to_run):
            record = run_task((i, item))
            if record is None:
                stats["skipped"] += 1
                continue
            write_task_record(per_task_file, record)
            all_results.append(record)
            stats["success" if record["success"] else "failed"] += 1
            if (i + 1) % 5 == 0:
                done = stats["success"] + stats["failed"] + stats["error"]
                sr = stats["success"] / max(done, 1)
                print(f"  ── running stats: {done} done  success_rate={sr:.1%}  "
                      f"skipped={stats['skipped']} ──")
    else:
        # Parallel execution
        print(f"[parallel] Using {args.workers} workers")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_task, (i, item)): i
                for i, item in enumerate(tasks_to_run)
            }
            for future in as_completed(futures):
                record = future.result()
                if record is None:
                    stats["skipped"] += 1
                    continue
                write_task_record(per_task_file, record)
                all_results.append(record)
                stats["success" if record["success"] else "failed"] += 1
                done = stats["success"] + stats["failed"] + stats["error"]
                if done % 5 == 0:
                    sr = stats["success"] / max(done, 1)
                    print(f"  ── {done}/{n_total} done  success_rate={sr:.1%}  "
                          f"skipped={stats['skipped']} ──")

    elapsed_total = time.time() - t_global

    summary = build_summary(all_results, args.mode, elapsed_total)
    summary["benchmarks"] = args.benchmark
    summary["workers"] = args.workers
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    skills_usage = build_skills_usage(all_results)
    skills_usage_file.write_text(json.dumps(skills_usage, indent=2, ensure_ascii=False))

    print("\n" + "=" * 65)
    print(f"MICA Evaluation — mode={args.mode}  benchmarks={args.benchmark}")
    print("=" * 65)
    print(f"  Tasks run      : {summary['total_tasks']}")
    print(f"  Success        : {summary['success']}  ({summary['success_rate']:.1%})")
    print(f"  Failed         : {summary['failed']}")
    print(f"  Avg steps      : {summary['avg_steps']}")
    print(f"  Avg patch      : {summary['avg_patch_bytes']:.0f} bytes")
    print(f"  With skills    : {summary['tasks_with_skills_injected']}")
    print(f"  Total time     : {summary['total_elapsed_s']}s")
    print(f"\n  per_task.jsonl : {per_task_file}")
    print(f"  summary.json   : {summary_file}")
    print(f"  skills_usage   : {skills_usage_file}")
    print("=" * 65)

    if skills_usage["retrieval_counts"]:
        print("\nTop 5 most retrieved skills:")
        for name, cnt in list(skills_usage["retrieval_counts"].items())[:5]:
            suc = skills_usage["success_co_occurrence"].get(name, 0)
            print(f"  {name[:55]:<55} retrieved={cnt}  success_co={suc}")


if __name__ == "__main__":
    main()
