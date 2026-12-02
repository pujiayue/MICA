#!/usr/bin/env python3
"""Freeze exact Qwen3.5-9B pure-method localizations for paired new L1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919")
SOURCE = Path("/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    if not (SOURCE / "official_eval/evaluation/OFFICIAL_COMPLETE").is_file():
        raise RuntimeError("Qwen9B pure-method official evaluation is not complete")
    selected = json.loads((SOURCE / "frozen/test_unresolved.json").read_text())
    if len(selected) != 90 or len(set(selected)) != 90:
        raise RuntimeError("expected frozen 90-case Qwen9B test failure set")
    frozen = ROOT / "frozen_localizations"
    frozen.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"model": "Qwen3.5-9B", "dataset": "swe_lite", "case_count": 90,
                      "source": str(SOURCE), "arms": {}}
    for backend, source_arm, expected_method in (
        ("agentracer", "agenttracer_v2", "agenttracer_v2"),
        ("llmjudge", "llm_as_judge", "llm_as_judge"),
    ):
        ledger = SOURCE / "arms" / source_arm / "generation/results.jsonl"
        indexed: dict[str, dict] = {}
        for row in rows(ledger):
            task_id = str(row.get("task_id") or "")
            if task_id in selected:
                indexed[task_id] = row
        if set(indexed) != set(selected):
            raise RuntimeError(f"{backend} source coverage mismatch: {len(indexed)}/90")
        frozen_rows = []
        for task_id in selected:
            row = dict(indexed[task_id])
            first = (row.get("rounds") or [None])[0]
            if not isinstance(first, dict):
                raise RuntimeError(f"{backend} lacks first-round diagnosis: {task_id}")
            step_id = str(first.get("error_step_id") or row.get("error_step_id") or "")
            if not step_id or not str(first.get("ca_feedback") or "").strip():
                raise RuntimeError(f"{backend} missing locator feedback: {task_id}")
            if not str(row.get("locate_reason") or "").strip():
                raise RuntimeError(f"{backend} missing locator reason: {task_id}")
            if str(row.get("feedback_model") or "").lower() != "qwen3.5-9b":
                raise RuntimeError(f"{backend} cross-model diagnosis: {task_id}")
            if str(row.get("feedback_method") or "").lower() != expected_method:
                raise RuntimeError(f"{backend} wrong locator backend: {task_id}")
            trajectories = list((SOURCE / "frozen/trajectories").glob(f"{task_id}_*.jsonl"))
            if len(trajectories) != 1:
                raise RuntimeError(f"missing original frozen trajectory: {task_id}")
            trajectory = trajectories[0]
            evidence = rows(trajectory)
            meta = next((r for r in evidence if r.get("record_type") == "meta"), None)
            steps = {r.get("step_id"): r for r in evidence if r.get("record_type") == "step"}
            if not meta or str(meta.get("trajectory_id")) != str(row.get("trajectory_id")):
                raise RuntimeError(f"{backend} trajectory mismatch: {task_id}")
            if step_id not in steps:
                raise RuntimeError(f"{backend} locator step absent from trajectory: {task_id}")
            row["error_step_id"] = step_id
            row["error_step_index"] = int(steps[step_id]["step_index"])
            frozen_rows.append(row)
        output = frozen / f"{backend}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in frozen_rows)
        if output.is_file() and output.read_text() != content:
            raise RuntimeError(f"immutable localization ledger changed: {output}")
        if not output.is_file():
            output.write_text(content)
        manifest["arms"][backend] = {
            "source_ledger": str(ledger),
            "source_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
            "frozen_ledger": str(output),
            "frozen_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "cases": 90,
        }
    target = frozen / "manifest.json"
    value = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if target.is_file() and target.read_text() != value:
        raise RuntimeError("immutable localization manifest changed")
    if not target.is_file():
        target.write_text(value)
    print(value)


if __name__ == "__main__":
    main()
