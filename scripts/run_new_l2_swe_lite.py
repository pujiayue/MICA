#!/usr/bin/env python3
"""Prospective all-test runner for the canonical current-step-only L2."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from run_formal_mica_online_swe_20260826 import (  # noqa: E402
    agent_image,
    append_jsonl,
    image_exists,
    latest_rows,
    write_predictions,
)


def capture_patch_against_base(worktree: str, base_commit: str) -> str:
    """Capture the disposable worktree against the immutable task base commit."""
    if not worktree or not base_commit:
        return ""
    staged = subprocess.run(
        ["git", "add", "-A"], cwd=worktree, capture_output=True, text=True,
        timeout=60, check=False,
    )
    if staged.returncode != 0:
        return ""
    diff = subprocess.run(
        ["git", "diff", "--cached", "--binary", base_commit, "--"],
        cwd=worktree, capture_output=True, text=True, timeout=60, check=False,
    )
    return diff.stdout if diff.returncode == 0 else ""


def load_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(payload, list) or not all(isinstance(value, str) for value in payload):
        raise ValueError("select must contain a JSON list or one case ID per line")
    if not payload or len(payload) != len(set(payload)):
        raise ValueError("select must be nonempty and unique")
    return payload


def generation_finished(row: dict[str, Any]) -> bool:
    """Return whether a case has a final prediction, including audited empties."""
    return row.get("generation_complete") is True and (
        bool(str(row.get("final_patch") or "").strip())
        or row.get("terminal_unresolved") is True
    )


def empty_patch_attempt_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        task_id = str(row.get("task_id") or "")
        if task_id and row.get("final_failure_reason") == "empty_patch_retry_required":
            counts[task_id] = counts.get(task_id, 0) + 1
    return counts


def terminalize_empty_patch(row: dict[str, Any], attempts: int) -> dict[str, Any]:
    """Record a deterministic repeated empty patch as an unresolved outcome."""
    terminal = dict(row)
    terminal.update({
        "generation_complete": True,
        "terminal_unresolved": True,
        "final_failure_reason": "empty_patch_terminal_unresolved",
        "empty_patch_attempts": attempts,
        "terminalized_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    return terminal


def list_field(task: dict[str, Any], *names: str) -> list[str]:
    value: Any = None
    for name in names:
        if task.get(name) is not None:
            value = task[name]
            break
    if value is None:
        return []
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = [value]
        value = decoded
    if not isinstance(value, list):
        raise ValueError(f"invalid task test list: {names[0]}")
    return [str(item) for item in value]


def run_task(
    *, task: dict[str, Any], method: str, config: dict[str, Any],
    runtime: Any, output_dir: Path,
) -> dict[str, Any]:
    from openhands.sdk.workspace import LocalWorkspace
    from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner
    from run_ca_rewind_loop import cleanup_workspace, prepare_workspace

    task_id = str(task["instance_id"])
    image = agent_image(task_id)
    started = time.time()
    # After a DinD restart the daemon cache is intentionally empty, while the
    # audited OCI archive on persistent storage is still intact.  The shared
    # prepare_workspace() path restores that exact image when explicitly
    # enabled; rejecting the case before it runs would bypass the recovery.
    if (
        not image_exists(image)
        and os.environ.get("MICA_AUTO_RESTORE_AGENT_IMAGE") != "1"
    ):
        return {
            "task_id": task_id, "method_id": method,
            "generation_complete": False,
            "infrastructure_error": "runtime_image_missing",
            "runtime_image": image, "elapsed_s": 0.0,
        }
    act_config = dict(config["llm"]["act_agent"])
    act_config["skills_evolution"] = {"enabled": False}
    act_config["trajectory_dir"] = str(output_dir / "trajectories")
    dual = DualAgentRunner(DualAgentConfig(
        act_config=act_config,
        critical_config=dict(config["llm"].get("critical_agent") or act_config),
        max_interventions=0,
        enable_generic_step_checker=False,
        formal_l2=True,
        new_l2_runtime=runtime,
        harmony_tool_name_compat=True,
    ))
    fail_to_pass = list_field(task, "FAIL_TO_PASS", "fail_to_pass")
    pass_to_pass = list_field(task, "PASS_TO_PASS", "pass_to_pass")
    test_patch = str(task.get("test_patch") or "")
    local_worktree = ""
    try:
        local_worktree = prepare_workspace(
            repo=str(task["repo"]),
            base_commit=str(task["base_commit"]),
            task_unique_id=f"{task_id}_{method}",
            instance_id=task_id,
        )
        instruction = (
            f"The isolated repository is already available at {local_worktree}. "
            "Start by changing to that directory. Do not use the network or install packages.\n\n"
            f"{task['problem_statement']}"
        )
        with LocalWorkspace(working_dir=local_worktree) as workspace:
            result = dual.run(
                task_id=task_id,
                task_description=instruction,
                workspace=workspace,
                workspace_cwd=local_worktree,
                benchmark="swebench_lite",
                split="test",
                task_fail_to_pass=fail_to_pass,
                task_test_patch=test_patch,
                task_pass_to_pass=pass_to_pass,
                task_meta=task,
            )
        base_relative_patch = capture_patch_against_base(
            local_worktree, str(task["base_commit"]),
        )
        patch = base_relative_patch or str(result.final_patch or "")
        generation_complete = result.error is None and bool(patch.strip())
        return {
            "task_id": task_id,
            "method_id": method,
            "generation_complete": generation_complete,
            "final_failure_reason": (
                None if generation_complete else (
                    "empty_patch_retry_required"
                    if result.error is None else "runner_error"
                )
            ),
            "final_patch": patch,
            "trajectory_id": result.trajectory_id,
            "trajectory_path": result.trajectory_path,
            "total_steps": result.total_steps,
            "runner_finished": result.success,
            "runner_error": result.error,
            "l2_interventions": result.l2_interventions,
            "repair_revision": runtime.protocol["gate"].get("repair_revision", "v1"),
            "harmony_tool_name_compat": True,
            "runtime_image": image,
            "workspace_transport": (
                "persistent_oci_direct_testbed"
                if Path(local_worktree).name.startswith("image_oci_")
                else "buildkit_exported_local"
            ),
            "patch_capture": (
                "index_vs_task_base_commit" if base_relative_patch
                else "runner_final_patch"
            ),
            "elapsed_s": round(time.time() - started, 1),
        }
    except Exception as exc:
        return {
            "task_id": task_id, "method_id": method,
            "generation_complete": False,
            "infrastructure_error": f"workspace_or_runner_failed: {exc}",
            "runtime_image": image,
            "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        if local_worktree:
            cleanup_workspace(local_worktree)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("L2",), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument(
        "--repair-ids", type=Path,
        help="Audited subset of the frozen all-test select; results are NOT a new all-test score.",
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--skills-dir", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path, required=True)
    parser.add_argument("--knowledge-library", type=Path, required=True)
    parser.add_argument("--knowledge-manifest", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=150)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-id", default="gptoss-20b")
    parser.add_argument("--dataset-id", default="swe_lite")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-empty-patch-retries", type=int, default=3)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    args = parser.parse_args()

    if args.max_empty_patch_retries < 1:
        raise SystemExit("max-empty-patch-retries must be at least 1")

    if os.environ.get("MICA_BUILDKIT_ONLY") != "1":
        raise SystemExit("new L2 requires audited BuildKit local-worktree transport")
    selected_all = load_ids(args.select)
    if len(selected_all) != args.expected_count:
        raise SystemExit(
            f"prospective all-test violation: expected={args.expected_count} got={len(selected_all)}"
        )
    from l2_disjoint_lanes import partition
    repair_ids = load_ids(args.repair_ids) if args.repair_ids else None
    if repair_ids is not None:
        unknown_repair = set(repair_ids) - set(selected_all)
        if unknown_repair:
            raise SystemExit(f"repair IDs outside frozen test select: {sorted(unknown_repair)[:5]}")
        selected_queue = [case for case in selected_all if case in set(repair_ids)]
    else:
        selected_queue = selected_all
    selected = partition(selected_queue, args.worker_index, args.worker_count)
    selected = selected[:args.limit] if args.limit else selected
    tasks_payload = json.loads(args.tasks.read_text(encoding="utf-8"))
    tasks = {str(row["instance_id"]): row for row in tasks_payload}
    unknown = [case for case in selected if case not in tasks]
    if unknown:
        raise SystemExit(f"selected IDs absent from frozen task metadata: {unknown[:5]}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    from mica.evaluation.new_l2_live_runtime import NewL2LiveRuntime
    from mica.evaluation.new_method_entry import NewOnlineExperimentEntry

    args.output_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    worker_lock = (args.output_dir / '.worker.lock').open('a')
    try:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('worker already owns this lane')
    entry = NewOnlineExperimentEntry(
        method_id=args.method,
        model=args.model_id,
        dataset=args.dataset_id,
        execution_phase="phase_aware",
        select_path=args.select,
        expected_all_test_count=args.expected_count,
        gate_calibration_path=args.calibration,
        knowledge_library_path=args.knowledge_library,
        knowledge_manifest_path=args.knowledge_manifest,
        localization_artifact_root=args.output_dir / "localizations",
    )
    runtime = NewL2LiveRuntime(
        entry=entry,
        config=config,
        skills_dir=args.skills_dir,
        memory_dir=args.memory_dir,
    )
    protocol = dict(runtime.protocol)
    if repair_ids is not None:
        # Entry validation still checks the original frozen all-test split;
        # this metadata must not mislabel the executed subset as all-test.
        protocol["prospective_all_test"] = False
        protocol["evaluation_scope"] = "repair_subset"
    identity = {
        "schema_version": 2,
        "protocol_id": (
            "l2_adaptive_current_step_v3"
            if protocol["gate"].get("repair_revision") == "v3_current_step"
            else "l2_repaired_v2" if protocol["gate"].get("repair_revision") == "v2"
            else "new_l2_transactional_multisignal_swe_lite_v1"
        ),
        "act_config": dict(config["llm"]["act_agent"]),
        "tool_dispatch_revision": "harmony_registered_tool_name_v1",
        "redo_acceptance": (
            "single_current_action_reexecuted_final_official_eval_pending"
            if protocol["gate"].get("repair_revision") == "v3_current_step"
            else "official_testspec_validated_or_revert"
            if protocol["gate"].get("repair_revision") == "v2" else "legacy_v1"
        ),
        "method_id": args.method,
        "dataset": args.dataset_id,
        "model_id": args.model_id,
        "prospective_all_test": repair_ids is None,
        "evaluation_scope": "repair_subset" if repair_ids is not None else "prospective_all_test",
        "repair_ids_path": str(args.repair_ids) if args.repair_ids else None,
        "repair_subset_count": len(repair_ids) if repair_ids is not None else None,
        "expected_count": args.expected_count,
        "worker_index": args.worker_index,
        "worker_count": args.worker_count,
        "owned_cases": selected,
        "historical_only": False,
        "max_empty_patch_retries": args.max_empty_patch_retries,
        "protocol": protocol,
    }
    (args.output_dir / "METHOD_IDENTITY.json").write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    results = args.output_dir / "results.jsonl"
    predictions = args.output_dir / "predictions.jsonl"
    latest = latest_rows(results)
    empty_attempts = empty_patch_attempt_counts(results)
    consecutive_infrastructure_errors = 0
    completed = {case for case, row in latest.items() if generation_finished(row)}
    for index, task_id in enumerate(selected, 1):
        if args.stop_file is not None and args.stop_file.is_file():
            print(f"bounded stop requested: {args.stop_file}", flush=True)
            break
        if task_id in completed:
            continue
        previous = latest.get(task_id, {})
        if (
            previous.get("final_failure_reason") == "empty_patch_retry_required"
            and empty_attempts.get(task_id, 0) >= args.max_empty_patch_retries
        ):
            row = terminalize_empty_patch(previous, empty_attempts[task_id])
            append_jsonl(results, row)
            write_predictions(results, predictions, args.model_name)
            latest[task_id] = row
            completed.add(task_id)
            print(
                f"[{index}/{len(selected)}] {args.method} {task_id} "
                f"terminal_unresolved after {empty_attempts[task_id]} empty patches",
                flush=True,
            )
            continue
        print(f"[{index}/{len(selected)}] {args.method} {task_id}", flush=True)
        row = run_task(
            task=tasks[task_id], method=args.method, config=config,
            runtime=runtime, output_dir=args.output_dir,
        )
        row["worker_index"] = args.worker_index
        if row.get("final_failure_reason") == "empty_patch_retry_required":
            attempts = empty_attempts.get(task_id, 0) + 1
            empty_attempts[task_id] = attempts
            if attempts >= args.max_empty_patch_retries:
                row = terminalize_empty_patch(row, attempts)
        append_jsonl(results, row)
        write_predictions(results, predictions, args.model_name)
        latest[task_id] = row
        if generation_finished(row):
            completed.add(task_id)
        print(
            f"complete={row.get('generation_complete')} steps={row.get('total_steps')} "
            f"patch={len(row.get('final_patch') or '')} "
            f"error={row.get('infrastructure_error') or row.get('runner_error') or ''}",
            flush=True,
        )
        if row.get("runner_error") or row.get("infrastructure_error"):
            consecutive_infrastructure_errors += 1
        else:
            consecutive_infrastructure_errors = 0
        if consecutive_infrastructure_errors >= 3:
            import hashlib
            code_root = Path(__file__).resolve().parents[1]
            monitored = [code_root / name for name in (
                "mica/evaluation/dual_agent_runner.py", "mica/evaluation/new_l2_live_runtime.py",
                "mica/evaluation/three_layer_scheduler.py")]
            digest = hashlib.sha256(b"".join(p.read_bytes() for p in monitored)).hexdigest()
            (args.output_dir.parent / "INFRASTRUCTURE_CIRCUIT_OPEN.json").write_text(json.dumps({
                "reason": "three_consecutive_runtime_errors", "task_id": task_id,
                "last_error": row.get("runner_error") or row.get("infrastructure_error"),
                "code_digest": digest,
            }, indent=2) + "\n")
            print("INFRASTRUCTURE_CIRCUIT_OPEN: three consecutive runtime errors; no further cases dispatched", flush=True)
            break

    latest = latest_rows(results)
    done = sum(generation_finished(latest.get(case, {})) for case in selected)
    terminal_unresolved = sum(
        latest.get(case, {}).get("terminal_unresolved") is True for case in selected
    )
    summary = {
        **identity,
        "selected": len(selected),
        "generation_complete": done,
        "generation_missing": len(selected) - done,
        "terminal_unresolved": terminal_unresolved,
        "predictions": str(predictions),
        "official_status": "pending_external_official_evaluator",
    }
    (args.output_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if done != len(selected):
        return 10
    (args.output_dir / ".generation_complete").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
