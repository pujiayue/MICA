#!/usr/bin/env python3
"""Convert completed GAIA OpenHands histories into MICA trajectory JSONL files."""

from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_ids(path: Path) -> set[str]:
    if path.suffix == ".json":
        return {str(value) for value in json.loads(path.read_text())}
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def text_content(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value or "")
    content = value.get("content")
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content
        )
    return json.dumps(value, ensure_ascii=False)


def latest_rows(patterns: list[str], selected: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, tuple[int, dict[str, Any]]] = {}
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(value) for value in glob.glob(pattern, recursive=True))
    for path in sorted(set(paths), key=lambda item: (item.stat().st_mtime_ns, str(item))):
        for line in path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(row.get("instance_id") or "")
            if task_id in selected and not row.get("error") and row.get("history"):
                rows[task_id] = (path.stat().st_mtime_ns, row)
    return {task_id: value[1] for task_id, value in rows.items()}


def convert(task_id: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    history = list(row.get("history") or [])
    observations = {
        str(event.get("tool_call_id")): text_content(event.get("observation"))
        for event in history
        if event.get("kind") == "ObservationEvent" and event.get("tool_call_id")
    }
    instance = row.get("instance") or {}
    now = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = [
        {
            "record_type": "meta",
            "trajectory_id": f"gaia-{task_id}",
            "task_id": task_id,
            "task_description": str(instance.get("Question") or row.get("instruction") or ""),
            "benchmark": "gaia_validation",
            "started_at": now,
            "finished_at": now,
            "success": False,
            "total_steps": 0,
            "model": str(row.get("model_name_or_path") or ""),
            "final_patch": "",
        }
    ]
    step_index = 0
    for event in history:
        if event.get("kind") != "ActionEvent" or event.get("source") != "agent":
            continue
        step_index += 1
        action = event.get("action") or {}
        records.append(
            {
                "record_type": "step",
                "step_id": str(event.get("id") or f"{task_id}-step-{step_index}"),
                "step_index": step_index,
                "timestamp": str(event.get("timestamp") or now),
                "action_type": str(action.get("kind") or event.get("tool_name") or "action"),
                "action_content": json.dumps(action, ensure_ascii=False),
                "observation": observations.get(str(event.get("tool_call_id")), ""),
                "raw_llm_output": "",
                "pre_action_state_path": None,
                "metadata": {"tool_call_id": event.get("tool_call_id")},
            }
        )
    records[0]["total_steps"] = step_index
    records.append(
        {
            "record_type": "finish",
            "success": False,
            "total_steps": step_index,
            "finished_at": now,
            "final_patch": "",
            "error": "",
        }
    )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", required=True)
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selected = read_ids(args.select)
    rows = latest_rows(args.input_glob, selected)
    missing = sorted(selected - set(rows))
    if missing:
        parser.error(f"missing valid GAIA histories for {len(missing)} IDs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task_id in sorted(selected):
        records = convert(task_id, rows[task_id])
        (args.output_dir / f"{task_id}.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        )
    print(json.dumps({"exported": len(rows), "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
