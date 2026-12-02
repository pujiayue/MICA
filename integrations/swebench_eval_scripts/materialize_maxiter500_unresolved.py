#!/usr/bin/env python3
"""Materialize max-iteration policy outcomes for Lite/Verified baselines.

The experiment protocol treats a run that reaches 500 iterations as a terminal
baseline failure. Its captured patch and archived conversation become the CA
Rewind input; no 700+ iteration baseline retry is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def patch_text(row: dict[str, Any]) -> str:
    test_result = row.get("test_result")
    if isinstance(test_result, dict) and isinstance(test_result.get("git_patch"), str):
        return test_result["git_patch"]
    for key in ("model_patch", "git_patch", "patch", "diff"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def archived_history(run_dir: Path, instance_id: str) -> list[dict[str, Any]]:
    archives = sorted(
        (run_dir / "conversations").glob("*.tar.gz"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not archives:
        return []
    events: list[dict[str, Any]] = []
    with tarfile.open(archives[0], "r:gz") as archive:
        members = sorted(
            (member for member in archive.getmembers() if "/events/event-" in member.name),
            key=lambda member: member.name,
        )
        for member in members:
            handle = archive.extractfile(member)
            if handle is None:
                continue
            try:
                event = json.loads(handle.read().decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def selected_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(item) for item in data}
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def candidates(generation_roots: list[Path], selected: set[str] | None) -> dict[str, tuple[Path, dict[str, Any]]]:
    by_id: dict[str, list[tuple[float, Path, dict[str, Any]]]] = {}
    for root in generation_roots:
        for error_file in root.rglob("output_errors.jsonl"):
            for row in read_jsonl(error_file):
                instance_id = row.get("instance_id")
                metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                error = str(row.get("error") or "")
                if (
                    not isinstance(instance_id, str)
                    or (selected is not None and instance_id not in selected)
                    or metadata.get("max_iterations") != 500
                    or "MaxIterationsReached" not in error
                ):
                    continue
                by_id.setdefault(instance_id, []).append((error_file.stat().st_mtime, error_file.parent, row))

    chosen: dict[str, tuple[Path, dict[str, Any]]] = {}
    for instance_id, attempts in by_id.items():
        attempts.sort(key=lambda item: item[0], reverse=True)
        with_patch = [item for item in attempts if patch_text(item[2]).strip()]
        _, run_dir, row = (with_patch or attempts)[0]
        chosen[instance_id] = (run_dir, row)
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-root", action="append", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--select", type=Path)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    selected = selected_ids(args.select)
    rows = candidates([path.resolve() for path in args.generation_root], selected)
    manifest: list[dict[str, Any]] = []
    for instance_id, (run_dir, source_row) in sorted(rows.items()):
        case_dir = args.eval_root.resolve() / safe_id(instance_id)
        case_dir.mkdir(parents=True, exist_ok=True)
        status_path = case_dir / "status.json"
        previous: dict[str, Any] = {}
        if status_path.exists():
            try:
                previous = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                previous = {}

        row = dict(source_row)
        history = row.get("history")
        if not isinstance(history, list) or not history:
            row["history"] = archived_history(run_dir, instance_id)
        patch = patch_text(row)
        prediction = case_dir / "prediction.maxiter500.jsonl"
        atomic_write(prediction, json.dumps(row, ensure_ascii=False) + "\n")
        status = {
            "instance_id": instance_id,
            "status": "unresolved",
            "resolution_policy": "max_iterations_500_terminal",
            "dataset": args.dataset,
            "max_iterations": 500,
            "patch_available": bool(patch.strip()),
            "patch_chars": len(patch),
            "history_events": len(row.get("history") or []),
            "source_run_dir": str(run_dir),
            "prediction_jsonl": str(prediction),
            "previous_status": previous.get("status"),
            "materialized_at": now(),
        }
        atomic_write(status_path, json.dumps(status, indent=2, sort_keys=True) + "\n")
        manifest.append(status)

    manifest_path = args.eval_root.resolve() / "maxiter500_policy_manifest.json"
    atomic_write(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "terminal_unresolved": len(manifest),
                "with_patch": sum(1 for row in manifest if row["patch_available"]),
                "with_history": sum(1 for row in manifest if row["history_events"] > 0),
                "manifest": str(manifest_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
