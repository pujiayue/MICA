#!/usr/bin/env python3
"""Freeze the official-unresolved L2 terminal trajectories for new L3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(path: Path) -> list[str]:
    try:
        values = json.loads(path.read_text())
    except json.JSONDecodeError:
        values = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    result = [str(value) for value in values]
    if not result or len(result) != len(set(result)):
        raise ValueError("all-test selection must be nonempty and unique")
    return result


def latest(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("task_id"):
            rows[str(row["task_id"])] = row
    return rows


def official_statuses(ids: list[str], directory: Path, allow_partial: bool) -> dict[str, str]:
    status = {}
    for task_id in ids:
        path = directory / f"{task_id}.json"
        value = str(json.loads(path.read_text()).get("status") or "") if path.is_file() else "pending"
        if value not in {"resolved", "unresolved"}:
            if allow_partial and value in {"pending", "eval_error", ""}:
                continue
            raise RuntimeError(f"non-binary official L2 status for {task_id}: {value}")
        status[task_id] = value
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("L3-AgentTracer", "L3-LLMJudge"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--all-test", type=Path, required=True)
    parser.add_argument("--l2-results", type=Path, required=True)
    parser.add_argument("--l2-status-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--knowledge-library", type=Path, required=True)
    parser.add_argument("--knowledge-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Stage only officially graded failures while the remaining CPU eval runs")
    args = parser.parse_args()

    from mica.evaluation.new_method_entry import NewOnlineExperimentEntry

    ids = read_ids(args.all_test)
    entry = NewOnlineExperimentEntry(
        method_id=args.method,
        model=args.model_id,
        dataset="swe_lite",
        execution_phase="phase_aware",
        select_path=args.all_test,
        expected_all_test_count=len(ids),
        gate_calibration_path=args.calibration,
        knowledge_library_path=args.knowledge_library,
        knowledge_manifest_path=args.knowledge_manifest,
        localization_artifact_root=args.output_dir / "localizations",
    )
    protocol = entry.validate()
    rows = latest(args.l2_results)
    if set(ids) - set(rows):
        raise RuntimeError("L2 ledger is incomplete")
    status = official_statuses(ids, args.l2_status_dir, args.allow_partial)
    unresolved = [task_id for task_id in ids if status.get(task_id) == "unresolved"]
    old_identity_path = args.output_dir / "METHOD_IDENTITY.json"
    old_identity = json.loads(old_identity_path.read_text()) if old_identity_path.is_file() else {}
    previous_sources = {row["task_id"]: row for row in old_identity.get("sources", [])}
    if set(previous_sources) - set(unresolved):
        raise RuntimeError("previously frozen official failures changed; refusing to mutate L3 inputs")
    trajectories = args.output_dir / "input_trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    sources = []
    for task_id in unresolved:
        row = rows[task_id]
        if not row.get("generation_complete") or not (
            str(row.get("final_patch") or "").strip() or row.get("terminal_unresolved") is True
        ):
            raise RuntimeError(f"invalid L2 generation used for L3: {task_id}")
        source = Path(str(row.get("trajectory_path") or ""))
        if not source.is_file():
            raise RuntimeError(f"missing L2 terminal trajectory for {task_id}: {source}")
        if task_id in previous_sources and sha(source) != previous_sources[task_id]["source_sha256"]:
            raise RuntimeError(f"frozen L2 trajectory changed: {task_id}")
        rendered = []
        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("record_type") == "finish":
                item["success"] = False
                item["l3_terminal_official_unresolved"] = True
            rendered.append(item)
        target = trajectories / f"{task_id}.jsonl"
        if task_id in previous_sources:
            if not target.is_file() or sha(target) != previous_sources[task_id]["derived_sha256"]:
                raise RuntimeError(f"frozen derived L3 trajectory changed: {task_id}")
            sources.append(previous_sources[task_id])
            continue
        temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        temporary.write_text("".join(
            json.dumps(item, ensure_ascii=False) + "\n" for item in rendered
        ), encoding="utf-8")
        os.replace(temporary, target)
        sources.append({
            "task_id": task_id,
            "source": str(source),
            "source_sha256": sha(source),
            "derived": str(target),
            "derived_sha256": sha(target),
        })
    tasks_path = args.output_dir / "fallback_tasks.json"
    tasks_path.write_text(json.dumps(unresolved, indent=2) + "\n")
    identity = {
        "schema_version": 1,
        "method_id": args.method,
        "model_id": args.model_id,
        "composition": "corresponding_new_L2_then_terminal_new_L1",
        "prospective_all_test": True,
        "all_test_count": len(ids),
        "l2_resolved_reused": sum(value == "resolved" for value in status.values()),
        "l2_official_pending": len(ids) - len(status),
        "input_selection_complete": len(status) == len(ids),
        "streaming_official_eval": args.allow_partial,
        "terminal_l1_fallback_count": len(unresolved),
        "terminal_localization_policy": "fresh_and_immutable_on_L2_final_failed_trajectory",
        "mi_skills_role": "post_localization_redo_guidance_only",
        "protocol": protocol,
        "sources": sources,
    }
    (args.output_dir / "METHOD_IDENTITY.json").write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({
        "method": args.method,
        "all_test": len(ids),
        "l2_resolved_reused": sum(value == "resolved" for value in status.values()),
        "fallback": len(unresolved),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
