"""
run_test_inference.py — 测试阶段推理脚本（无 ground truth）。

与 run_ca_rewind_loop.py（训练阶段）的核心区别：
  - 训练阶段：外部 Locator 提供错误步骤 + ca.evolve()（需要 ground truth error_step_id）
  - 测试阶段：ca.analyze()（自包含；TracerV2 内部定位 + MI 分析），无需标注数据

流程：
  1. 加载轨迹（可包含成功轨迹，由 CA 自行判断）
  2. ca.analyze(traj_path) → AnalysisResult
  3. no_error_detected=True → 记录为 pass，跳过 rewind
  4. 有错误 → generate_act_feedback → rewind re-execute（最多 max_rounds 轮）
  5. 三分类反思：capability / analysis / feedback

用法：
  uv run python scripts/run_test_inference.py --traj-dir data/trajectories/train --limit 20
  uv run python scripts/run_test_inference.py --traj-dir data/trajectories/train --limit 100 --exp-tag e45_test_infer
  uv run python scripts/run_test_inference.py --no-rewind  # 只做 CA 推理，不 rewind
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
_SDK_ROOT = PROJECT_ROOT.parent / "agent_safety" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
              "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MAX_ROUNDS = 3
FEEDBACK_SKILL_ID = "skill_feedback_summary"


# ---------------------------------------------------------------------------
# Re-use builder helpers from run_ca_rewind_loop
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _get_feedback_skill_content(ca) -> str | None:
    try:
        skill = ca.skill_manager.get_skill(FEEDBACK_SKILL_ID)
        return skill.description if skill else None
    except Exception:
        return None


def _save_feedback_skill(ca, feedback_text: str, change_summary: str = "") -> None:
    try:
        existing = ca.skill_manager.get_skill(FEEDBACK_SKILL_ID)
        if existing:
            ca.skill_manager.update(
                FEEDBACK_SKILL_ID,
                description=feedback_text,
                success_criteria=existing.success_criteria,
                change_summary=change_summary or "test_inference feedback update",
            )
        else:
            ca.skill_manager.add_with_id(FEEDBACK_SKILL_ID, {
                "name": "Feedback Summary",
                "description": feedback_text,
                "applicable_error_types": ["all"],
                "success_criteria": "Act Agent successfully applies feedback to fix the task",
                "tool_calls": [],
            })
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class InferenceRoundResult:
    round_num: int
    ca_feedback: str
    rewind_success: bool
    new_trajectory_path: str
    reflection_reason: str | None = None
    reflection_explanation: str | None = None
    revised_guidance: str | None = None
    elapsed_s: float = 0.0


@dataclass
class TestInferenceResult:
    trajectory_id: str
    task_id: str
    # CA 分析结果
    no_error_detected: bool = False
    predicted_step_id: str | None = None
    predicted_error_type: str | None = None
    ca_confidence: float = 0.0
    ca_mechanism: str = ""
    # Rewind 结果
    rounds: list[InferenceRoundResult] = field(default_factory=list)
    final_success: bool = False
    final_failure_reason: str | None = None
    ca_analysis_failed: bool = False
    error: str | None = None
    elapsed_total_s: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rounds"] = [asdict(r) for r in self.rounds]
        return d


# ---------------------------------------------------------------------------
# Collect trajectories (all — not just failures)
# ---------------------------------------------------------------------------

def collect_trajectories(traj_dir: str, limit: int | None, failures_only: bool = False):
    """Load trajectories; optionally filter to failures only."""
    from mica.act_agent.trajectory_recorder import TrajectoryRecorder
    pairs = []
    for fp in sorted(Path(traj_dir).glob("*.jsonl")):
        if limit and len(pairs) >= limit:
            break
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if not steps:
            continue
        if failures_only and meta.success:
            continue
        pairs.append((fp, meta, steps))
    return pairs


# ---------------------------------------------------------------------------
# Rewind helpers (shared with run_ca_rewind_loop patterns)
# ---------------------------------------------------------------------------

def _run_pytest_capture(workspace: str, fail_to_pass: list[str] | None) -> str:
    if not fail_to_pass or not workspace:
        return ""
    import subprocess
    try:
        r = subprocess.run(
            ["python", "-m", "pytest", "--tb=no", "-q"] + fail_to_pass,
            cwd=workspace, capture_output=True, text=True, timeout=120,
        )
        return (r.stdout + r.stderr)[:2000]
    except Exception as e:
        return str(e)


def prepare_workspace(repo: str, base_commit: str, task_unique_id: str = "") -> str:
    """Prepare a clean git worktree at base_commit. Falls back to tempdir."""
    import tempfile, threading, subprocess
    from collections import defaultdict
    _HOST_REPO_CACHE = "/tmp/swebench_repos"

    if not repo or not base_commit:
        return tempfile.mkdtemp(prefix="mica_test_infer_")

    repo_name = repo.replace("/", "__")
    host_repo_path = Path(_HOST_REPO_CACHE) / repo_name
    worktree_path = Path(tempfile.mkdtemp(prefix=f"mica_ti_{task_unique_id[:12]}_"))

    try:
        if not host_repo_path.exists():
            host_repo_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", f"https://github.com/{repo}.git", str(host_repo_path)],
                check=True, capture_output=True, timeout=120,
            )
        subprocess.run(
            ["git", "-C", str(host_repo_path), "worktree", "add",
             str(worktree_path), base_commit],
            check=True, capture_output=True, timeout=60,
        )
        return str(worktree_path)
    except Exception:
        return str(worktree_path)


# ---------------------------------------------------------------------------
# Core: process one trajectory (test-phase inference)
# ---------------------------------------------------------------------------

def process_one(
    traj_path: Path,
    meta,
    steps: list,
    ca,
    replay_engine,
    max_rounds: int,
    output_root: Path,
    task_meta: dict | None,
    no_rewind: bool = False,
    confidence_threshold: float = 0.25,
) -> TestInferenceResult:
    """
    Test-phase inference for one trajectory.

    Step 1: ca.analyze() — TracerV2 定位 + MI 分析（无需 ground truth）
    Step 2: no_error_detected → record pass, return early
    Step 3: generate_act_feedback → rewind re-execute（最多 max_rounds 轮）
    Step 4: 三分类反思（capability / analysis / feedback）
    """
    t0 = time.time()
    result = TestInferenceResult(
        trajectory_id=meta.trajectory_id,
        task_id=meta.task_id,
    )

    # --- Step 1: CA analyze() (self-contained localization + MI analysis) ---
    try:
        analysis = ca.analyze(trajectory_path=str(traj_path),
                              confidence_threshold=confidence_threshold)
    except Exception as e:
        result.ca_analysis_failed = True
        result.error = f"CA analyze() failed: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    result.no_error_detected = analysis.no_error_detected
    result.predicted_step_id = analysis.predicted_step_id
    result.predicted_error_type = analysis.predicted_error_type
    result.ca_confidence = analysis.confidence
    result.ca_mechanism = analysis.mechanism_explanation[:300]

    # --- Step 2: no_error_detected → pass ---
    if analysis.no_error_detected:
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Step 3: generate feedback ---
    _fb_skill = _get_feedback_skill_content(ca)
    try:
        feedback = ca.generate_act_feedback(
            str(traj_path), analysis,
            feedback_skill_content=_fb_skill,
        )
    except Exception as e:
        result.error = f"Feedback generation failed: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    if no_rewind:
        # Dry-run mode: CA inference only, skip rewind
        result.rounds.append(InferenceRoundResult(
            round_num=1,
            ca_feedback=feedback,
            rewind_success=False,
            new_trajectory_path="(no-rewind)",
        ))
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Step 4: Rewind re-execute loop ---
    _repo = (task_meta or {}).get("repo", "")
    _commit = (task_meta or {}).get("base_commit", "")
    _ftp = (task_meta or {}).get("FAIL_TO_PASS") or (task_meta or {}).get("fail_to_pass")
    if isinstance(_ftp, str):
        _ftp = json.loads(_ftp)
    fail_to_pass = list(_ftp) if _ftp else None

    current_feedback = feedback
    last_pytest_output: str = ""
    error_step_id = analysis.error_step_id or (
        analysis.predicted_step_id or ""
    )

    for round_num in range(1, max_rounds + 1):
        t_round = time.time()
        output_traj_dir = output_root / meta.trajectory_id[:8] / f"round{round_num}"
        output_traj_dir.mkdir(parents=True, exist_ok=True)

        try:
            workspace = prepare_workspace(
                repo=_repo, base_commit=_commit,
                task_unique_id=f"{meta.task_id}_ti_r{round_num}",
            )
        except Exception as e:
            result.rounds.append(InferenceRoundResult(
                round_num=round_num, ca_feedback=current_feedback,
                rewind_success=False, new_trajectory_path="",
                reflection_reason="capability",
                reflection_explanation=f"Workspace preparation failed: {e}",
                elapsed_s=time.time() - t_round,
            ))
            result.final_failure_reason = "capability"
            break

        try:
            sandbox_state = replay_engine.replay_until(
                trajectory_path=str(traj_path),
                step_id=error_step_id,
                workspace=None,
            )
        except Exception as e:
            result.ca_analysis_failed = True
            result.error = f"replay_until failed: {e}"
            result.elapsed_total_s = time.time() - t0
            return result

        try:
            task_result = replay_engine.inject_and_continue(
                state=sandbox_state,
                intervention=current_feedback,
                output_dir=str(output_traj_dir),
                workspace_override=workspace,
            )
            new_traj_path = task_result.trajectory_path
            last_pytest_output = _run_pytest_capture(workspace, fail_to_pass)
            rewind_success = task_result.success or bool(
                last_pytest_output and "passed" in last_pytest_output
                and "failed" not in last_pytest_output
                and "error" not in last_pytest_output.lower()
            )
        except Exception as e:
            result.rounds.append(InferenceRoundResult(
                round_num=round_num, ca_feedback=current_feedback,
                rewind_success=False, new_trajectory_path="",
                reflection_reason="capability",
                reflection_explanation=f"inject_and_continue failed: {e}",
                elapsed_s=time.time() - t_round,
            ))
            result.final_failure_reason = "capability"
            break

        if rewind_success:
            result.rounds.append(InferenceRoundResult(
                round_num=round_num, ca_feedback=current_feedback,
                rewind_success=True, new_trajectory_path=new_traj_path,
                elapsed_s=time.time() - t_round,
            ))
            result.final_success = True
            # 成功：将有效反馈存入 feedback summary skill
            try:
                _save_feedback_skill(
                    ca, current_feedback,
                    change_summary=f"test_inference success r{round_num} {meta.trajectory_id[:8]}",
                )
            except Exception:
                pass
            break

        # Still failed — reflect
        reflection: dict = {}
        if round_num < max_rounds:
            try:
                reflection = ca.reflect_on_failure(
                    task_description=meta.task_description,
                    ca_feedback=current_feedback,
                    new_trajectory_path=new_traj_path,
                )
            except Exception:
                reflection = {"failure_reason": "capability",
                              "explanation": "reflection error",
                              "revised_guidance": None}

        result.rounds.append(InferenceRoundResult(
            round_num=round_num, ca_feedback=current_feedback,
            rewind_success=False, new_trajectory_path=new_traj_path,
            reflection_reason=reflection.get("failure_reason"),
            reflection_explanation=reflection.get("explanation"),
            revised_guidance=reflection.get("revised_guidance"),
            elapsed_s=time.time() - t_round,
        ))
        failure_reason = reflection.get("failure_reason", "capability")
        result.final_failure_reason = failure_reason

        if failure_reason == "capability":
            break

        elif failure_reason == "analysis":
            # 重新运行 analyze + generate_act_feedback
            try:
                analysis = ca.analyze(trajectory_path=str(traj_path),
                                      confidence_threshold=confidence_threshold)
                if analysis.no_error_detected:
                    break
                error_step_id = analysis.error_step_id or analysis.predicted_step_id or error_step_id
                current_feedback = ca.generate_act_feedback(
                    str(traj_path), analysis,
                    previous_attempts=[{
                        "feedback": current_feedback,
                        "reflection": reflection.get("explanation", ""),
                    }],
                    test_failure_output=last_pytest_output or None,
                    feedback_skill_content=_get_feedback_skill_content(ca),
                )
            except Exception:
                break

        else:
            # failure_reason == "feedback"：更新 skill + 用新 skill 重生成 feedback
            revised = reflection.get("revised_guidance", "")
            if revised:
                try:
                    _save_feedback_skill(
                        ca, revised,
                        change_summary=f"test_inference revised r{round_num} {meta.trajectory_id[:8]}",
                    )
                except Exception:
                    pass
            _fb_skill_updated = _get_feedback_skill_content(ca)
            try:
                current_feedback = ca.generate_act_feedback(
                    str(traj_path), analysis,
                    previous_attempts=[{
                        "feedback": current_feedback,
                        "reflection": reflection.get("explanation", ""),
                        "revised_guidance": revised,
                    }],
                    test_failure_output=last_pytest_output or None,
                    feedback_skill_content=_fb_skill_updated,
                )
            except Exception:
                break

    result.elapsed_total_s = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="测试阶段推理：CA analyze() → no_error pass / rewind re-execute"
    )
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--traj-dir", default="data/trajectories/train",
                    help="轨迹目录（可包含成功轨迹；CA 自行判断）")
    ap.add_argument("--skills-dir", default="data/critical_agent_skills")
    ap.add_argument("--library", default="data/skills/library_diverse.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--no-rewind", action="store_true", default=False,
                    help="只做 CA 推理（analyze+feedback），跳过 rewind 重执行")
    ap.add_argument("--failures-only", action="store_true", default=False,
                    help="只处理 meta.success=False 的轨迹（跳过成功轨迹，加速）")
    ap.add_argument("--confidence-threshold", type=float, default=0.25,
                    help="CA 置信度阈值，低于此值时 no_error_detected=True（默认 0.25）")
    ap.add_argument("--no-thinking", dest="enable_thinking",
                    action="store_false", default=True)
    ap.add_argument("--rewind-temperature", type=float, default=None)
    ap.add_argument("--exp-tag", type=str, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)

    # Re-use builder helpers from run_ca_rewind_loop
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from run_ca_rewind_loop import (
        load_task_metadata, build_critical_agent, build_replay_engine,
    )

    task_meta_index = load_task_metadata()
    print(f"[INFO] Loaded metadata for {len(task_meta_index)} SWE-bench tasks")

    pairs = collect_trajectories(args.traj_dir, args.limit, args.failures_only)
    if not pairs:
        print(f"[ERROR] No trajectories found in {args.traj_dir}")
        sys.exit(1)
    print(f"[INFO] Processing {len(pairs)} trajectories "
          f"({'failures only' if args.failures_only else 'all'})")

    ca = build_critical_agent(cfg, args.skills_dir, args.library,
                              enable_thinking=args.enable_thinking)
    replay_engine = build_replay_engine(cfg, rewind_temperature=args.rewind_temperature)

    exp_tag = args.exp_tag or "test_inference"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"data/evaluation/{exp_tag}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_out_root = Path("data/trajectories/test_infer") / ts
    if not args.no_rewind:
        traj_out_root.mkdir(parents=True, exist_ok=True)

    results: list[TestInferenceResult] = []
    n_pass = 0      # no_error_detected
    n_success = 0   # rewind succeeded
    n_ca_failed = 0

    for i, (traj_path, meta, steps) in enumerate(pairs, 1):
        task_meta = task_meta_index.get(meta.task_id)
        print(f"\n  [{i}/{len(pairs)}] {meta.task_id}", flush=True)

        res = process_one(
            traj_path=traj_path,
            meta=meta,
            steps=steps,
            ca=ca,
            replay_engine=replay_engine,
            max_rounds=args.max_rounds,
            output_root=traj_out_root,
            task_meta=task_meta,
            no_rewind=args.no_rewind,
            confidence_threshold=args.confidence_threshold,
        )
        results.append(res)

        if res.no_error_detected:
            status = "PASS (no error)"
            n_pass += 1
        elif res.ca_analysis_failed:
            status = "✗ ca_failed"
            n_ca_failed += 1
        elif res.final_success:
            status = "✓ SUCCESS"
            n_success += 1
        else:
            status = f"✗ {res.final_failure_reason or 'unknown'}"

        n_rounds = len(res.rounds)
        t_s = res.elapsed_total_s
        conf_str = f"conf={res.ca_confidence:.2f}" if not res.no_error_detected else ""
        print(f"     {status}  [{n_rounds} rounds, {t_s:.0f}s]  {conf_str}")

        # Persist incrementally
        with open(out_dir / "results.jsonl", "a") as f:
            f.write(json.dumps(res.to_dict()) + "\n")

    n = len(results)
    n_rewind_attempted = n - n_pass - n_ca_failed
    _rw_pct = f"{100*n_success/n_rewind_attempted:.1f}%" if n_rewind_attempted else "N/A"
    print(f"""
{'='*60}
Test Inference Summary
{'='*60}
  Total trajectories  : {n}
  No error (pass)     : {n_pass}/{n} ({100*n_pass/n:.1f}% if n else 0)
  CA analysis failed  : {n_ca_failed}/{n}
  Rewind attempted    : {n_rewind_attempted}/{n}
  Rewind succeeded    : {n_success}/{n_rewind_attempted} ({_rw_pct} of attempted)
  Overall improvement : {n_success}/{n} ({100*n_success/n:.1f}% if n else 0)
  Output              : {out_dir}
{'='*60}
""")

    summary = {
        "timestamp": ts,
        "exp_tag": exp_tag,
        "n_total": n,
        "n_pass_no_error": n_pass,
        "n_ca_failed": n_ca_failed,
        "n_rewind_attempted": n_rewind_attempted,
        "n_success": n_success,
        "success_rate_overall": n_success / n if n else 0.0,
        "success_rate_rewind": n_success / n_rewind_attempted if n_rewind_attempted else 0.0,
        "no_rewind": args.no_rewind,
        "failures_only": args.failures_only,
        "max_rounds": args.max_rounds,
        "confidence_threshold": args.confidence_threshold,
        "traj_dir": args.traj_dir,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[output] {out_dir}/summary.json")


if __name__ == "__main__":
    main()
