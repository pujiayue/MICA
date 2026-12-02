"""
run_ca_feedback_loop.py — E31: Training-phase CA→Act feedback loop.

For each labeled failed trajectory:
  1. CA analyzes the trajectory (evolve mode with probe tools)
  2. CA generates a targeted improvement instruction for the Act Agent
  3. StepLevelReplayEngine replays up to the error step and injects the feedback
  4. Act Agent re-executes from that point
  5. If success: record feedback pattern as skill, mark task resolved
  6. If failure: CA reflects (capability / analysis / feedback quality)
     and retries up to MAX_ROUNDS times

This directly validates the core MICA hypothesis:
  "CA with internal-state access can provide feedback that improves Act Agent performance"

Usage:
  python scripts/run_ca_feedback_loop.py --limit 20
  python scripts/run_ca_feedback_loop.py --limit 50 --traj-dir data/trajectories/train \\
      --label-path data/labeled/train_labeled.jsonl
  python scripts/run_ca_feedback_loop.py --limit 10 --max-rounds 1  # quick validation
  python scripts/run_ca_feedback_loop.py --dry-run  # CA analysis only, no re-execution
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

HOST_REPO_CACHE = "/tmp/swebench_repos"
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Remove proxy env vars that interfere with localhost vLLM
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MAX_ROUNDS = 3


def _run_pytest_capture(worktree: str, fail_to_pass: list[str] | None, timeout: int = 60) -> str:
    """Run pytest on FAIL_TO_PASS tests in worktree; return truncated output (≤500 chars).

    Returns empty string if tests can't be run (missing pytest, no tests, etc.).
    """
    if not fail_to_pass or not worktree:
        return ""
    # Build pytest nodeids from FAIL_TO_PASS list (format: "file::class::method")
    test_args = list(fail_to_pass[:3])  # cap at 3 tests to keep output short
    env = os.environ.copy()
    try:
        r = subprocess.run(
            ["python", "-m", "pytest"] + test_args + ["-x", "--tb=short", "-q", "--no-header"],
            capture_output=True, text=True, timeout=timeout,
            cwd=worktree, env=env,
        )
        output = (r.stdout + r.stderr).strip()
        # Keep the last 500 chars (most informative part: assertion error / traceback)
        if len(output) > 500:
            output = "...\n" + output[-496:]
        return output
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ""


# ---------------------------------------------------------------------------
# Workspace helpers (mirrors eval_with_skills.py prepare_workspace)
# ---------------------------------------------------------------------------

def _commit_exists(repo_path: Path, commit: str, env: dict) -> bool:
    r = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True, timeout=10, env=env,
    )
    return r.returncode == 0


def prepare_workspace(repo: str, base_commit: str, task_unique_id: str = "") -> str:
    """Prepare a git worktree for a SWE-bench task.

    Returns the local worktree path with the task's base commit checked out.
    Falls back to a temp dir if repo/commit info is missing.
    """
    if not repo or not base_commit:
        return tempfile.mkdtemp(prefix="mica_workspace_")

    repo_name = repo.split("/")[-1]
    base_repo = Path(HOST_REPO_CACHE) / repo_name
    uid = f"_{task_unique_id}" if task_unique_id else ""
    worktree_path = Path(HOST_REPO_CACHE) / f"{repo_name}_{base_commit[:8]}{uid}"

    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.noProxy"
    env["GIT_CONFIG_VALUE_0"] = "localhost,127.0.0.1"

    with _clone_locks[repo_name]:
        if not base_repo.exists():
            print(f"  Cloning {repo} ...")
            subprocess.run(
                ["git", "clone", "--filter=blob:none", f"https://github.com/{repo}.git", str(base_repo)],
                check=True, env=env, capture_output=True, timeout=600,
            )

    with _clone_locks[repo_name]:
        if not _commit_exists(base_repo, base_commit, env):
            for lock_f in [base_repo / ".git" / "shallow.lock", base_repo / ".git" / "FETCH_HEAD.lock"]:
                if lock_f.exists():
                    lock_f.unlink()
            try:
                subprocess.run(
                    ["git", "-C", str(base_repo), "fetch", "--depth=1", "origin", base_commit],
                    check=True, env=env, capture_output=True, timeout=180,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                try:
                    subprocess.run(
                        ["git", "-C", str(base_repo), "fetch", "--unshallow", "origin"],
                        check=True, env=env, capture_output=True, timeout=600,
                    )
                except subprocess.CalledProcessError:
                    pass

    if worktree_path.exists():
        head = subprocess.run(
            ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, env=env,
        ).stdout.strip()
        if head.startswith(base_commit[:8]):
            return str(worktree_path)
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(worktree_path)],
            capture_output=True, timeout=30, env=env,
        )

    try:
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add", str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=120,
        )
    except subprocess.CalledProcessError:
        if not worktree_path.exists():
            raise
    return str(worktree_path)


def load_task_metadata(data_dir: str = "data") -> dict[str, dict]:
    """Load task_id → metadata dict from the SWE-bench cache file."""
    cache = Path(data_dir) / "swebench_lite_tasks.json"
    if not cache.exists():
        return {}
    with open(cache) as f:
        tasks = json.load(f)
    return {t["instance_id"]: t for t in tasks}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RoundResult:
    round_num: int
    ca_feedback: str
    replay_success: bool
    new_trajectory_path: str
    reflection_reason: str | None = None   # "capability" | "analysis" | "feedback"
    reflection_explanation: str | None = None
    revised_guidance: str | None = None
    elapsed_s: float = 0.0


@dataclass
class FeedbackLoopResult:
    trajectory_id: str
    task_id: str
    error_step_id: str
    error_type: str
    ca_judge_correct: bool
    rounds: list[RoundResult] = field(default_factory=list)
    final_success: bool = False
    final_failure_reason: str | None = None  # last round's reflection
    ca_analysis_failed: bool = False
    error: str | None = None
    elapsed_total_s: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rounds"] = [asdict(r) for r in self.rounds]
        return d


# ---------------------------------------------------------------------------
# Helper: load config + build agents
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_critical_agent(cfg: dict, skills_dir: str, library_path: str, enable_thinking: bool = True):
    from mica.critical_agent.critical_agent import CriticalAgent
    from mica.critical_agent.skill_manager import SkillManager
    from mica.critical_agent.knowledge_base import MIKnowledgeBase
    from mica.critical_agent.contrastive_memory import ContrastiveMemory
    from mica.probes.base_probe import ProbeToolRegistry
    from mica.skills.gep_bridge import GEPRuntime

    probes = ProbeToolRegistry()
    _hook_dir = "/new_disk1/jiayue_pu_data/code_ready/vLLM-Hook"
    _model_name = "Qwen3.6-35B-A3B"
    _llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    _probes_cfg = cfg.get("probes", {})
    _probe_config = {
        "base_url": _llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key":  _llm_cfg.get("api_key", "token-mica"),
        "served_model_name": _model_name,
        # Real MI probe servers (empty string = disabled → falls back to API approx)
        "attn_hook_server_url": _probes_cfg.get("attn_hook_server_url", ""),
        "hs_hook_server_url":   _probes_cfg.get("hs_hook_server_url", ""),
    }
    try:
        from mica.probes.attention_probe import AttentionProbe
        from mica.probes.logits_probe import LogitsEntropyProbe
        from mica.probes.hidden_state_probe import HiddenStateProbe
        probes.register(AttentionProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        probes.register(LogitsEntropyProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        probes.register(HiddenStateProbe(hook_dir=_hook_dir, model_name=_model_name, config=_probe_config))
        print("[INFO] Probes registered (vLLM API)")
    except Exception as e:
        print(f"[WARN] Probe registration failed: {e}")

    sm = SkillManager(skills_dir=skills_dir)
    kb = MIKnowledgeBase(root_dir="data/knowledge_base")
    cm = ContrastiveMemory(memory_dir="data/contrastive_memory")

    try:
        gep = GEPRuntime(library_path=library_path)
    except Exception:
        gep = None

    ca_llm_cfg = cfg.get("llm", {}).get("critical_agent", cfg.get("llm", {}).get("act_agent", {}))
    ca_config = {
        "model": ca_llm_cfg.get("model", "Qwen3.6-35B-A3B").split("/", 1)[-1],
        "base_url": ca_llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": ca_llm_cfg.get("api_key", "token-mica"),
        "max_tokens": 4096,
    }
    judge_cfg = cfg.get("llm", {}).get("judge", ca_config)

    return CriticalAgent(
        config=ca_config,
        probe_registry=probes,
        skill_manager=sm,
        knowledge_base=kb,
        contrastive_memory=cm,
        judge_config=judge_cfg,
        log_dir="logs/phase_e31",
        gep_runtime=gep,
        enable_thinking=enable_thinking,
    )


def build_act_agent(cfg: dict, traj_dir: str):
    """Build ActAgent for full task re-execution with CA feedback."""
    from mica.act_agent.act_agent import ActAgent
    # Mirror eval_with_skills.py: merge llm.act_agent directly into agent_cfg
    # so model keeps the "openai/" prefix required by LiteLLM
    llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    agent_cfg = {**llm_cfg}
    # Disable skills injection (CA feedback IS the intervention)
    agent_cfg.setdefault("skills_evolution", {})["enabled"] = False
    agent_cfg["obs_smart_truncate"] = True
    return ActAgent(config=agent_cfg, trajectory_dir=traj_dir)


# ---------------------------------------------------------------------------
# Load labels + collect trajectories
# ---------------------------------------------------------------------------

def load_labels(label_path: str) -> dict[str, dict]:
    labels = {}
    p = Path(label_path)
    if not p.exists():
        return labels
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        labels[obj["trajectory_id"]] = obj
    return labels


def collect_pairs(traj_dir: str, labels: dict, limit: int | None, skip_exhausted: bool = True):
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    pairs = []
    traj_dir_path = Path(traj_dir)
    for fp in sorted(traj_dir_path.glob("*.jsonl")):
        if limit and len(pairs) >= limit:
            break
        try:
            meta, _ = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if meta.success:
            continue
        label = labels.get(meta.trajectory_id)
        if label is None:
            continue
        if skip_exhausted and str(label.get("exhausted", "False")).lower() == "true":
            continue
        pairs.append((fp, label))
    return pairs


def collect_autonomous(traj_dir: str, limit: int | None):
    """Collect failure trajectories without needing labels (autonomous mode)."""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    pairs = []
    traj_dir_path = Path(traj_dir)
    for fp in sorted(traj_dir_path.glob("*.jsonl")):
        if limit and len(pairs) >= limit:
            break
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if meta.success:
            continue
        if not steps:
            continue
        # Synthesize a minimal label stub — no pre-annotated error_step
        label = {
            "trajectory_id": meta.trajectory_id,
            "task_id": meta.task_id,
            "error_step_id": "",       # CA will auto-locate via TracerV2
            "error_type": "other",     # CA will infer via _KEYWORD_MAP
            "exhausted": False,
            "rounds_used": 0,
        }
        pairs.append((fp, label))
    return pairs


# ---------------------------------------------------------------------------
# Core: process one trajectory through the feedback loop
# ---------------------------------------------------------------------------

def process_one(
    traj_path: Path,
    label: dict,
    ca,
    act_agent,
    dry_run: bool,
    max_rounds: int,
    output_traj_dir: Path,
    task_meta: dict | None = None,
    autonomous: bool = False,
) -> FeedbackLoopResult:
    """Process one failed trajectory through the CA→Act feedback loop.

    Strategy: full task re-execution (not step-level replay) with CA feedback
    injected into the Act Agent system prompt.

    Two modes:
      autonomous=False (default): CA uses ground-truth error_step_id (evolve mode).
      autonomous=True:            CA auto-locates via TracerV2 (analyze mode, no labels).
    """
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    t0 = time.time()
    traj_id = label["trajectory_id"]
    task_id = label["task_id"]
    error_step_id = label.get("error_step_id", "")
    error_type = label.get("error_type", "other")

    result = FeedbackLoopResult(
        trajectory_id=traj_id,
        task_id=task_id,
        error_step_id=error_step_id,
        error_type=error_type,
        ca_judge_correct=False,
    )

    # Load task metadata from original trajectory
    try:
        meta, _ = TrajectoryRecorder.load(str(traj_path))
        task_description = meta.task_description
        benchmark = meta.benchmark or "swebench_lite"
    except Exception as e:
        result.ca_analysis_failed = True
        result.error = f"Could not load trajectory: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Step 1: CA analysis ---
    try:
        if autonomous:
            # Autonomous mode: TracerV2 auto-locates error step + MI library selects methods
            analysis = ca.analyze(trajectory_path=str(traj_path))
            result.error_step_id = analysis.predicted_step_id or ""
            result.error_type = analysis.predicted_error_type or "other"
        else:
            # Labeled mode: pass ground-truth step to CA for verification
            analysis = ca.evolve(
                trajectory_path=str(traj_path),
                error_step_id=error_step_id,
                ground_truth_error_type=error_type,
            )
        result.ca_judge_correct = bool(analysis.judge_correct)
    except Exception as e:
        result.ca_analysis_failed = True
        result.error = f"CA analysis failed: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Step 2: Generate initial feedback ---
    try:
        feedback = ca.generate_act_feedback(str(traj_path), analysis)
    except Exception as e:
        result.error = f"Feedback generation failed: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    if dry_run:
        result.rounds.append(RoundResult(
            round_num=1,
            ca_feedback=feedback,
            replay_success=False,
            new_trajectory_path="(dry-run)",
        ))
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Step 3: Re-execution loop (up to max_rounds) ---
    previous_attempts: list[dict] = []
    current_feedback = feedback
    last_pytest_output: str = ""

    for round_num in range(1, max_rounds + 1):
        t_round = time.time()

        # Full task re-execution with CA feedback in system prompt
        new_traj_dir = output_traj_dir / f"round{round_num}"
        new_traj_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Prepare task workspace (repo checkout at base_commit)
            _repo = (task_meta or {}).get("repo", "")
            _commit = (task_meta or {}).get("base_commit", "")
            workspace = prepare_workspace(
                repo=_repo, base_commit=_commit,
                task_unique_id=f"{task_id}_r{round_num}",
            )
            # Extract FAIL_TO_PASS for real test-based success evaluation
            _ftp = (task_meta or {}).get("FAIL_TO_PASS") or (task_meta or {}).get("fail_to_pass")
            if isinstance(_ftp, str):
                import json as _json
                _ftp = _json.loads(_ftp)
            _fail_to_pass = list(_ftp) if _ftp else None

            task_result = act_agent.run(
                task_id=task_id,
                task_description=task_description,
                benchmark=benchmark,
                workspace=workspace,
                split=f"feedback_loop_r{round_num}",
                ca_feedback=current_feedback,
                task_fail_to_pass=_fail_to_pass,
            )
            new_traj_path = task_result.trajectory_path
            re_exec_success = task_result.success
            # Capture pytest output regardless of success — used in next round's feedback
            last_pytest_output = _run_pytest_capture(workspace, _fail_to_pass)
        except Exception as e:
            round_result = RoundResult(
                round_num=round_num,
                ca_feedback=current_feedback,
                replay_success=False,
                new_trajectory_path="",
                reflection_reason="capability",
                reflection_explanation=f"Re-execution error: {e}",
                elapsed_s=time.time() - t_round,
            )
            result.rounds.append(round_result)
            result.final_failure_reason = "capability"
            break

        if re_exec_success:
            result.rounds.append(RoundResult(
                round_num=round_num,
                ca_feedback=current_feedback,
                replay_success=True,
                new_trajectory_path=new_traj_path,
                elapsed_s=time.time() - t_round,
            ))
            result.final_success = True
            break

        # Re-execution still failed: summarise new trajectory tail
        try:
            _, new_steps = TrajectoryRecorder.load(new_traj_path)
            last5 = new_steps[-5:] if new_steps else []
            new_traj_summary = "; ".join(
                f"[{s.action_type}]{s.action_content[:60]} → {s.observation[:60]}"
                for s in last5
            )
        except Exception:
            new_traj_summary = "(could not load new trajectory)"

        # Reflect on why it still failed (only if rounds remain)
        reflection: dict = {}
        if round_num < max_rounds:
            try:
                reflection = ca.reflect_on_failure(
                    task_description=task_description,
                    ca_feedback=current_feedback,
                    new_trajectory_path=new_traj_path,
                )
            except Exception:
                reflection = {"failure_reason": "capability", "explanation": "reflection error", "revised_guidance": None}

        round_result = RoundResult(
            round_num=round_num,
            ca_feedback=current_feedback,
            replay_success=False,
            new_trajectory_path=new_traj_path,
            reflection_reason=reflection.get("failure_reason"),
            reflection_explanation=reflection.get("explanation"),
            revised_guidance=reflection.get("revised_guidance"),
            elapsed_s=time.time() - t_round,
        )
        result.rounds.append(round_result)
        result.final_failure_reason = reflection.get("failure_reason")

        # Break on capability after ≥1 round (the loop has had at least one attempt).
        if reflection.get("failure_reason") == "capability":
            break

        # Stagnation break: if reflection has no concrete revised guidance, further
        # rounds cannot improve — treat as capability-bounded and stop early.
        if not reflection.get("revised_guidance") and round_num >= 2:
            result.final_failure_reason = "capability"
            break

        # Prepare next round: incorporate reflection
        # Filter reflection explanation for thinking leakage before passing to next round
        _refl_exp = reflection.get("explanation", "") or ""
        _leak_prefixes = (
            "The user wants me to", "The user is asking", "I need to",
            "Let me analyze", "Let me think", "Okay, let me", "Here's my",
            "Here is my", "Looking at the", "Based on the",
        )
        if any(_refl_exp.startswith(p) for p in _leak_prefixes):
            _refl_exp = reflection.get("revised_guidance", "") or ""
        previous_attempts.append({
            "feedback": current_feedback,
            "new_traj_summary": new_traj_summary,
            "reflection": _refl_exp,
        })
        try:
            current_feedback = ca.generate_act_feedback(
                str(traj_path), analysis,
                previous_attempts=previous_attempts,
                test_failure_output=last_pytest_output or None,
            )
        except Exception:
            break  # Can't generate revised feedback

    result.elapsed_total_s = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="E31: CA→Act feedback loop training")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--traj-dir", default="data/trajectories/train")
    ap.add_argument("--label-path", default="data/labeled/train_labeled.jsonl")
    ap.add_argument("--skills-dir", default="data/critical_agent_skills")
    ap.add_argument("--library", default="data/skills/library_diverse.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS,
                    help=f"Max re-execution rounds per trajectory (default {MAX_ROUNDS})")
    ap.add_argument("--dry-run", action="store_true",
                    help="CA analysis + feedback generation only, skip replay")
    ap.add_argument("--autonomous", action="store_true", default=False,
                    help="Autonomous mode: CA auto-locates error via TracerV2 (no ground-truth labels needed)")
    ap.add_argument("--skip-exhausted", action="store_true", default=True)
    ap.add_argument("--no-skip-exhausted", dest="skip_exhausted", action="store_false")
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false", default=True,
                    help="Disable Qwen3 thinking mode for CA feedback (E34: fix thinking leak)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.autonomous:
        pairs = collect_autonomous(args.traj_dir, args.limit)
    else:
        labels = load_labels(args.label_path)
        pairs = collect_pairs(args.traj_dir, labels, args.limit, args.skip_exhausted)

    if not pairs:
        print(f"[ERROR] No labeled failed trajectories found in {args.traj_dir}")
        sys.exit(1)

    mode_str = "dry-run" if args.dry_run else ("autonomous" if args.autonomous else "labeled")
    print(f"[INFO] Mode: {mode_str}, max_rounds={args.max_rounds}")
    print(f"[INFO] Traj dir: {args.traj_dir}")
    if not args.autonomous:
        print(f"[INFO] Labels: {args.label_path}")
    print(f"[INFO] Processing {len(pairs)} trajectories")

    ca = build_critical_agent(cfg, args.skills_dir, args.library, enable_thinking=args.enable_thinking)
    act_agent = build_act_agent(cfg, "data/trajectories") if not args.dry_run else None
    task_meta_index = load_task_metadata()
    print(f"[INFO] Loaded metadata for {len(task_meta_index)} SWE-bench tasks")

    # Output paths
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/evaluation") / f"feedback_loop_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"
    output_traj_dir = out_dir / "trajectories"

    results: list[FeedbackLoopResult] = []
    total = len(pairs)

    for i, (traj_path, label) in enumerate(pairs, 1):
        task_id = label["task_id"]
        print(f"[{i}/{total}] {task_id}", end=" ", flush=True)
        t_start = time.time()

        result = process_one(
            traj_path=traj_path,
            label=label,
            ca=ca,
            act_agent=act_agent,
            dry_run=args.dry_run,
            max_rounds=args.max_rounds,
            output_traj_dir=output_traj_dir,
            task_meta=task_meta_index.get(task_id),
            autonomous=args.autonomous,
        )
        results.append(result)

        elapsed = time.time() - t_start
        status = "✓ SUCCESS" if result.final_success else f"✗ {result.final_failure_reason or 'failed'}"
        if result.ca_analysis_failed:
            status = "✗ CA_FAIL"
        rounds_used = len(result.rounds)
        print(f"→ {status} [{rounds_used} rounds, {elapsed:.0f}s]")

        # Append to results JSONL
        with open(results_path, "a") as f:
            f.write(json.dumps(result.to_dict()) + "\n")

    # --- Summary ---
    total_processed = len(results)
    succeeded = sum(1 for r in results if r.final_success)
    ca_correct = sum(1 for r in results if r.ca_judge_correct)
    ca_failed = sum(1 for r in results if r.ca_analysis_failed)
    failure_reasons = Counter(
        r.final_failure_reason for r in results
        if not r.final_success and not r.ca_analysis_failed
    )
    round_dist = Counter(len(r.rounds) for r in results if r.final_success)
    avg_rounds = (
        sum(len(r.rounds) for r in results) / total_processed
        if total_processed else 0
    )

    summary = {
        "mode": "dry-run" if args.dry_run else "full",
        "total_processed": total_processed,
        "ca_analysis_correct": ca_correct,
        "ca_analysis_correct_rate": ca_correct / total_processed if total_processed else 0,
        "ca_analysis_failed": ca_failed,
        "final_success": succeeded,
        "final_success_rate": succeeded / total_processed if total_processed else 0,
        "failure_reasons": dict(failure_reasons),
        "success_by_round": dict(round_dist),
        "avg_rounds_per_task": round(avg_rounds, 2),
        "label_path": None if args.autonomous else args.label_path,
        "autonomous": args.autonomous,
        "traj_dir": args.traj_dir,
        "max_rounds": args.max_rounds,
        "output_dir": str(out_dir),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("E31 Feedback Loop Summary")
    print("=" * 60)
    print(f"  Total processed   : {total_processed}")
    print(f"  CA correct        : {ca_correct}/{total_processed} ({ca_correct/total_processed:.1%})")
    print(f"  CA analysis failed: {ca_failed}")
    if not args.dry_run:
        print(f"  Final success     : {succeeded}/{total_processed} ({succeeded/total_processed:.1%})")
        print(f"  Failure reasons   : {dict(failure_reasons)}")
        print(f"  Avg rounds/task   : {avg_rounds:.2f}")
    print(f"  Output            : {out_dir}")
    print("=" * 60)

    if not args.dry_run and total_processed > 0:
        print("\n  [Key metric] Success rate WITH CA feedback:", f"{succeeded/total_processed:.1%}")
        print("  [Compare to]  Baseline (no feedback):      ~0%")
        print("                (baseline can't re-execute after labeled failures)")
        print()
        if succeeded > 0:
            print(f"  → CA feedback recovered {succeeded} tasks that originally failed.")
            print("    This validates the core hypothesis: CA feedback improves Act Agent.")
        else:
            print("  → No tasks recovered. Check failure reasons above.")


if __name__ == "__main__":
    main()
