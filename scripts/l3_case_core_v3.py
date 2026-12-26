"""Run one r0016 action trajectory in an isolated checkout."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tokenize
import tempfile
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from swe_workspace import image_exists, route_existing_official_image
from l3_v3_injector import L3V3Injector


def changed_python_syntax_error(worktree: str, base_commit: str) -> str | None:
    """Reject syntactically broken Python edits before they become predictions."""
    commands = (
        ["git", "diff", "--name-only", "--diff-filter=ACMRT", base_commit],
        ["git", "ls-files", "--others", "--exclude-standard"],
    )
    names: set[str] = set()
    for command in commands:
        result = subprocess.run(command, cwd=worktree, text=True, capture_output=True, check=True)
        names.update(result.stdout.splitlines())
    root = Path(worktree).resolve()
    for name in sorted(names):
        if not name.endswith(".py"):
            continue
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        try:
            with tokenize.open(path) as source:
                ast.parse(source.read(), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            return f"{name}: {exc}"
    return None


def run_task(
    task: dict[str, Any],
    config: dict[str, Any],
    injector: L3V3Injector,
    output_dir: Path,
    benchmark: str = "swebench_verified",
) -> dict[str, Any]:
    from openhands.sdk.workspace import LocalWorkspace
    from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner
    import run_ca_rewind_loop as workspace_backend
    from run_ca_rewind_loop import cleanup_workspace, prepare_workspace, _instance_image_candidates

    task_id = str(task["instance_id"])
    lane_cache = Path(os.environ["MICA_REPO_CACHE"])
    lane_cache.mkdir(parents=True, exist_ok=True)
    case_cache = Path(tempfile.mkdtemp(prefix="case_", dir=lane_cache))
    workspace_backend.HOST_REPO_CACHE = str(case_cache)
    started = time.time()
    bundle = injector.build_for_case(task_id, str(task["problem_statement"]))
    prefix = bundle.instructions if bundle.experience_names else ""
    method = "baseline" if injector.variant == "baseline" else "L3"
    audit = {
        "task_id": task_id,
        "method_id": method,
        "injection_phase": "before_case",
        "selected_experiences": list(bundle.experience_names),
        "source_tasks": list(bundle.source_task_ids),
        "selection_scores": bundle.selection_scores,
        "matched_triggers": bundle.matched_triggers,
        "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
        "prefix_chars": len(prefix),
        "prefix": prefix,
        "selection_frozen_before_act": True,
    }
    audit_dir = output_dir / "injection_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / f"{task_id}.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    docker_profile, previous_docker_env = route_existing_official_image(task_id)
    image = next(
        (
            candidate
            for candidate in _instance_image_candidates(task_id)
            if candidate.startswith("swebench/") and image_exists(candidate)
        ),
        None,
    )
    if image is None:
        for key, value in previous_docker_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(case_cache, ignore_errors=True)
        return {
            "task_id": task_id,
            "method_id": method,
            "generation_complete": False,
            "infrastructure_error": "runtime_image_missing",
            "runtime_image": image,
            "docker_profile": docker_profile,
            "elapsed_s": 0.0,
        }
    act = dict(config["llm"]["act_agent"])
    act["max_output_tokens"] = int(act.get("max_tokens", 8192))
    act["skills_evolution"] = {"enabled": False}
    act["trajectory_dir"] = str(output_dir / "trajectories")
    dual = DualAgentRunner(
        DualAgentConfig(
            act_config=act,
            critical_config=dict(config["llm"].get("critical_agent") or act),
            max_interventions=0,
            enable_generic_step_checker=False,
            harmony_tool_name_compat=True,
        )
    )
    local_worktree = ""
    try:
        local_worktree = prepare_workspace(
            repo=str(task["repo"]),
            base_commit=str(task["base_commit"]),
            task_unique_id=f"{task_id}_L3",
            instance_id=task_id,
        )
        check_image = image
        from mica.act_agent.instance_tools import instance_tools

        instruction = (
            f"Your isolated checkout is available at {local_worktree} and /testbed. "
            "Edit files and run tests directly here in the existing testbed environment. "
            "Do not install dependencies or use the network. No hidden tests are supplied.\n\n"
            f"{task['problem_statement']}\n\n"
            "Completion requirement for every case: make a real source-code change. "
            "A prose-only answer or an empty repository diff is incomplete. "
            "Before finishing, inspect git diff and run git diff --check. "
        )
        saved_check_audit = output_dir / "agent_test_audit" / f"{task_id}.jsonl"
        with instance_tools(
            task_id, str(task["base_commit"]), local_worktree, saved_check_audit
        ) as box:
            with LocalWorkspace(working_dir=local_worktree) as workspace:
                result = dual.run(
                    task_id=task_id,
                    task_description=instruction,
                    workspace=workspace,
                    workspace_cwd=local_worktree,
                    benchmark=benchmark,
                    split="test",
                    pre_case_prefix=prefix,
                )
            patch = box.diff()
            syntax_error = box.syntax_error() if patch.strip() else None
        if result.l2_interventions:
            raise RuntimeError("L3 unexpectedly executed an online L2 intervention")
        complete = result.error is None and bool(patch.strip()) and syntax_error is None
        return {
            "task_id": task_id,
            "method_id": method,
            "generation_complete": complete,
            "final_failure_reason": None
            if complete
            else (
                "runner_error"
                if result.error is not None
                else "empty_patch"
                if not patch.strip()
                else "invalid_python"
            ),
            "final_patch": patch,
            "trajectory_id": result.trajectory_id,
            "syntax_error": syntax_error,
            "variant": injector.variant,
            "official_agent_check_image": check_image,
            "agent_test_audit": str(saved_check_audit),
            "task_instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "trajectory_path": result.trajectory_path,
            "total_steps": result.total_steps,
            "runner_finished": result.success,
            "runner_error": result.error,
            "injected_experiences": list(bundle.experience_names),
            "injection_audit_path": str(audit_dir / f"{task_id}.json"),
            "pre_case_prompt_sha256": audit["prefix_sha256"],
            "online_intervention_count": 0,
            "rewind_count": 0,
            "runtime_image": image,
            "docker_profile": docker_profile,
            "case_workspace_cache": str(case_cache),
            "workspace_transport": "official_network_none",
            "patch_capture": "instance_diff_against_base_commit",
            "elapsed_s": round(time.time() - started, 1),
        }
    except Exception as exc:
        return {
            "task_id": task_id,
            "method_id": method,
            "generation_complete": False,
            "infrastructure_error": f"workspace_or_runner_failed: {exc}",
            "runtime_image": image,
            "docker_profile": docker_profile,
            "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        try:
            if local_worktree:
                cleanup_workspace(local_worktree)
        finally:
            shutil.rmtree(case_cache, ignore_errors=True)
            for key, value in previous_docker_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
