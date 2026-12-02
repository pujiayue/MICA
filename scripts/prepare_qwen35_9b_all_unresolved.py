#!/usr/bin/env python3
"""Build Qwen3.5-9B comparison inputs from every official Lite failure.

The provisional target contains every binary official failure currently known.
Once the seven baseline closure cases are official-binary, rerunning this tool
atomically freezes the final full-300 unresolved set and appends any newly
unresolved case without discarding completed comparison rows.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


CODE = Path("/root/MICA/code_ready")
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import manage_yingboyun_lite_skills_training as common  # noqa: E402
import run_yingboyun_lite_offline_diagnostics as diagnostics  # noqa: E402


ROOT = Path("/root/data/mica_experiments/qwen35_9b_swe_lite_full300")
ARTIFACTS = ROOT / "imported_from_gaoling138_20260911/artifacts"
IMPORTED_BASE = ARTIFACTS / "qwen35_9b_full_baseline_20260801"
IMPORTED_CLOSURE = ARTIFACTS / "qwen35_9b_lite_baseline_closure_20260909"
IMPORTED_FROZEN = (
    ARTIFACTS / "mica_frozen_act_qwen35_20260909/qwen35_9b/swe_lite"
)
ACTIVE = Path("/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b")
CANONICAL = ROOT / "current/final_baseline"
RUN_ROOT = (
    ROOT
    / "current/baseline/qwen35-9b-swe-lite-baseline-completion-20260912"
)
FULL300 = CODE / "data/splits/fullset_method_protocol_20260810/swe_lite_full300.txt"
DATASET = (
    CODE
    / "integrations/openhands-benchmarks/swebench_lite_tasks_local.json"
)
MODEL = "/root/data/models/Qwen3.5-9B"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def status_id(path: Path, value: dict) -> str:
    return str(value.get("instance_id") or path.parent.name.replace("--", "__"))


def collect_statuses(final: bool) -> tuple[dict[str, tuple[str, Path, str]], bool]:
    values: dict[str, tuple[str, Path, str]] = {}
    for phase, root in (
        ("imported_main", IMPORTED_BASE / "eval/lite_official"),
        ("imported_closure", IMPORTED_CLOSURE / "eval"),
    ):
        for path in root.glob("*/status.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            state = str(value.get("status") or "")
            if state in {"resolved", "unresolved"}:
                values[status_id(path, value)] = (state, path, phase)

    canonical_complete = (CANONICAL / "BASELINE_OFFICIAL_COMPLETE").is_file()
    if canonical_complete:
        for path in (CANONICAL / "status").glob("*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            state = str(value.get("status") or "")
            if state not in {"resolved", "unresolved"}:
                raise ValueError(f"non-binary canonical state: {path}: {state}")
            source = Path(str(value.get("canonical_source") or path))
            values[status_id(path, value)] = (
                state,
                source,
                str(value.get("canonical_source_phase") or "canonical"),
            )
    if final and not canonical_complete:
        raise ValueError("--final requires the canonical 300-case baseline marker")
    return values, canonical_complete


def matching_row(path: Path, task_id: str) -> tuple[dict, Path] | None:
    candidates = [
        row
        for row in read_rows(path)
        if str(row.get("instance_id") or "") == task_id
        and row.get("error") is None
        and bool(row.get("history"))
    ]
    if not candidates:
        return None
    return candidates[-1], path


def source_row(task_id: str, status: Path, phase: str) -> tuple[dict, Path]:
    direct = matching_row(status.parent / "prediction.jsonl", task_id)
    if direct:
        return direct

    done = RUN_ROOT / "state/done" / task_id
    if done.is_file():
        fields = dict(
            line.split("=", 1)
            for line in done.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        output = Path(fields.get("output", ""))
        for path in sorted(output.rglob("output*.jsonl"), reverse=True):
            found = matching_row(path, task_id)
            if found:
                return found

    # Three imported official folders lack their copied prediction.jsonl, but
    # their exact baseline rows remain in the imported generation ledgers.
    output_root = IMPORTED_BASE / "outputs/lite"
    for path in output_root.rglob("output.jsonl"):
        found = matching_row(path, task_id)
        if found:
            return found
    raise ValueError(
        f"no exact baseline trajectory row for official failure {task_id}: "
        f"phase={phase} status={status}"
    )


def write_trajectory(path: Path, meta, steps, final_patch: str) -> None:
    meta.success = False
    meta.total_steps = len(steps)
    meta.final_patch = final_patch
    rows = [{"record_type": "meta", **dataclasses.asdict(meta)}]
    rows.extend({"record_type": "step", **dataclasses.asdict(step)} for step in steps)
    rows.append(
        {
            "record_type": "finish",
            "success": False,
            "total_steps": len(steps),
            "finished_at": meta.finished_at,
            "final_patch": final_patch,
            "error": "official_baseline_unresolved",
        }
    )
    atomic_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    full = [line.strip() for line in FULL300.read_text().splitlines() if line.strip()]
    if len(full) != 300 or len(set(full)) != 300:
        raise ValueError("full300 split is not 300 unique cases")
    tasks = {
        str(item["instance_id"]): item
        for item in json.loads(DATASET.read_text(encoding="utf-8"))
    }
    statuses, canonical_complete = collect_statuses(args.final)
    unknown = [task_id for task_id in full if task_id not in statuses]
    unresolved = [
        task_id
        for task_id in full
        if task_id in statuses and statuses[task_id][0] == "unresolved"
    ]
    if args.final and unknown:
        raise ValueError(f"final target still has {len(unknown)} non-binary cases: {unknown}")

    trajectory_root = ACTIVE / "frozen/all_lite_unresolved_trajectories"
    trajectory_root.mkdir(parents=True, exist_ok=True)
    legacy = IMPORTED_FROZEN / "trajectories"
    old_ids = set(json.loads((IMPORTED_FROZEN / "unresolved.json").read_text()))
    evidence: list[dict] = []
    failures: list[dict] = []
    for task_id in unresolved:
        target = trajectory_root / f"{task_id}.jsonl"
        if target.is_file() and target.stat().st_size > 0:
            evidence.append({"task_id": task_id, "trajectory": str(target), "reused": True})
            continue
        if task_id in old_ids:
            candidates = sorted(legacy.glob(f"{task_id}_*.jsonl"))
            if len(candidates) != 1:
                failures.append({"task_id": task_id, "reason": f"legacy candidates={len(candidates)}"})
                continue
            shutil.copy2(candidates[0], target)
            evidence.append(
                {"task_id": task_id, "trajectory": str(target), "source": str(candidates[0])}
            )
            continue
        state, status, phase = statuses[task_id]
        try:
            row, row_path = source_row(task_id, status, phase)
            meta, steps = diagnostics.build_trajectory(
                tasks[task_id], row, MODEL, status.parent, row_path
            )
            if not steps:
                raise ValueError("baseline history has no agent actions")
            patch = common.row_patch(row)
            write_trajectory(target, meta, steps, patch)
            evidence.append(
                {
                    "task_id": task_id,
                    "trajectory": str(target),
                    "source_status": str(status),
                    "source_row": str(row_path),
                    "source_phase": phase,
                }
            )
        except Exception as exc:
            failures.append({"task_id": task_id, "reason": f"{type(exc).__name__}: {exc}"})

    if failures:
        atomic_json(ACTIVE / "frozen/all_lite_unresolved_build_failures.json", failures)
        raise ValueError(f"{len(failures)} official failures lack exact trajectories: {failures}")

    missing_trajectories = [
        task_id
        for task_id in unresolved
        if not (trajectory_root / f"{task_id}.jsonl").is_file()
    ]
    if missing_trajectories:
        raise AssertionError(missing_trajectories)

    target_text = "\n".join(unresolved) + "\n"
    revision = hashlib.sha256(target_text.encode()).hexdigest()
    revision_root = ACTIVE / "frozen/target_revisions" / revision
    atomic_text(revision_root / "test_unresolved.txt", target_text)
    atomic_json(revision_root / "test_unresolved.json", unresolved)
    atomic_text(ACTIVE / "frozen/test_unresolved.txt", target_text)
    atomic_json(ACTIVE / "frozen/test_unresolved.json", unresolved)
    manifest = {
        "schema_version": 2,
        "updated_at": now(),
        "dataset": "SWE-bench_Lite",
        "scope": "all official-eval unresolved cases among the full 300",
        "status": "final" if canonical_complete else "provisional",
        "known_binary": len(statuses),
        "unknown_pending_official_eval": unknown,
        "unresolved": len(unresolved),
        "trajectory_count": len(unresolved),
        "target_sha256": revision,
        "trajectory_root": str(trajectory_root),
        "legacy_90_preserved": len(old_ids),
        "evidence": evidence,
    }
    atomic_json(ACTIVE / "frozen/all_lite_unresolved_manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "evidence"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
