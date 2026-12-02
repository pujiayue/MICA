#!/usr/bin/env python3
"""Freeze final 300-case predictions after durable failed-case reruns."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SETUP_FILES_TO_REMOVE = {"pyproject.toml", "tox.ini", "setup.py"}


def read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(ids) != 300 or len(ids) != len(set(ids)):
        raise ValueError(f"canonical select must contain 300 unique IDs: {path}")
    return ids


def state_ids(run_root: Path, state: str) -> set[str]:
    root = run_root / "state" / state
    return {path.name for path in root.iterdir()} if root.is_dir() else set()


def marker_output(marker: Path) -> Path | None:
    if not marker.is_file():
        return None
    for line in marker.read_text(errors="replace").splitlines():
        if line.startswith("output="):
            output = Path(line.split("=", 1)[1])
            return output if output.is_dir() else None
    return None


def output_rows(attempt_root: Path, instance_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(attempt_root.glob("generation/**/output*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get("instance_id") == instance_id:
                rows.append(value)
    return rows


def attempt_number(path: Path) -> int:
    match = re.fullmatch(r"attempt-(\d+)", path.name)
    return int(match.group(1)) if match else -1


def select_row(run_root: Path, instance_id: str) -> tuple[dict[str, Any] | None, str]:
    done_marker = run_root / "state" / "done" / instance_id
    output = marker_output(done_marker)
    if output is not None:
        rows = output_rows(output, instance_id)
        if rows and rows[-1].get("error") is None:
            return rows[-1], str(output)

    case_root = run_root / "cases" / instance_id
    attempts = sorted(
        (path for path in case_root.glob("attempt-*") if path.is_dir()),
        key=attempt_number,
        reverse=True,
    )
    for attempt in attempts:
        rows = output_rows(attempt, instance_id)
        for row in reversed(rows):
            if row.get("error") is None:
                return row, str(attempt)
    return None, "terminal_generation_failure"


def remove_setup_files(patch: str) -> str:
    matches = list(re.finditer(r"^diff --git [^\n]*\n", patch, flags=re.MULTILINE))
    if not matches:
        return patch
    kept: list[str] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(patch)
        block = patch[match.start() : end]
        header = block.split("\n", 1)[0]
        parsed = re.match(r"diff --git a/(.+) b/(.+)", header)
        if parsed and ({parsed.group(1), parsed.group(2)} & SETUP_FILES_TO_REMOVE):
            continue
        kept.append(block)
    return "".join(kept)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_model(
    ids: list[str],
    model_name: str,
    base_root: Path,
    rerun_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    base_terminal = state_ids(base_root, "done") | state_ids(base_root, "failed")
    if base_terminal != set(ids):
        raise ValueError(
            f"base denominator mismatch for {model_name}: "
            f"terminal={len(base_terminal)} expected=300"
        )
    rerun_selected = state_ids(base_root, "failed")
    if rerun_selected:
        rerun_terminal = state_ids(rerun_root, "done") | state_ids(rerun_root, "failed")
        if rerun_terminal != rerun_selected:
            raise ValueError(
                f"rerun denominator mismatch for {model_name}: "
                f"terminal={len(rerun_terminal)} selected={len(rerun_selected)}"
            )

    model_root = output_root / model_name
    model_root.mkdir(parents=True, exist_ok=True)
    predictions_path = model_root / "predictions.jsonl"
    provenance_path = model_root / "provenance.jsonl"
    prediction_lines: list[str] = []
    provenance_lines: list[str] = []
    empty_patch = 0
    rerun_used = 0

    for instance_id in ids:
        source_kind = "base"
        source_root = base_root
        if instance_id in rerun_selected:
            source_kind = "failed_rerun"
            source_root = rerun_root
            rerun_used += 1
        row, source = select_row(source_root, instance_id)
        patch = ""
        if row is not None:
            result = row.get("test_result") or {}
            if isinstance(result, dict):
                patch = str(result.get("git_patch") or "")
            patch = patch or str(row.get("model_patch") or "")
        patch = remove_setup_files(patch)
        if not patch.strip():
            empty_patch += 1
        prediction_lines.append(
            json.dumps(
                {
                    "instance_id": instance_id,
                    "model_patch": patch,
                    "model_name_or_path": model_name,
                },
                ensure_ascii=False,
            )
        )
        provenance_lines.append(
            json.dumps(
                {
                    "instance_id": instance_id,
                    "source_kind": source_kind,
                    "source": source,
                    "empty_patch": not bool(patch.strip()),
                },
                ensure_ascii=False,
            )
        )

    predictions_path.write_text("\n".join(prediction_lines) + "\n")
    provenance_path.write_text("\n".join(provenance_lines) + "\n")
    summary = {
        "model_name_or_path": model_name,
        "instances": len(ids),
        "rerun_predictions_used": rerun_used,
        "empty_patch": empty_patch,
        "predictions": str(predictions_path),
        "predictions_sha256": sha256(predictions_path),
        "provenance": str(provenance_path),
        "provenance_sha256": sha256(provenance_path),
    }
    (model_root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-select", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--gpt-base-root", required=True, type=Path)
    parser.add_argument("--gpt-rerun-root", required=True, type=Path)
    parser.add_argument("--qwen-base-root", required=True, type=Path)
    parser.add_argument("--qwen-rerun-root", required=True, type=Path)
    args = parser.parse_args()

    ids = read_ids(args.master_select)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = [
        export_model(
            ids,
            "gptoss20b-act-baseline-final",
            args.gpt_base_root,
            args.gpt_rerun_root,
            args.output_root,
        ),
        export_model(
            ids,
            "qwen35-4b-act-baseline-final",
            args.qwen_base_root,
            args.qwen_rerun_root,
            args.output_root,
        ),
    ]
    manifest = {
        "schema_version": 1,
        "dataset": "SWE-bench_Lite",
        "split": "test",
        "instances_per_model": 300,
        "models": summaries,
    }
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
