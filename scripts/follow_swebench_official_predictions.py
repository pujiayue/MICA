#!/usr/bin/env python3
"""Officially evaluate each completed comparison prediction immediately."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
PYTHON = ROOT / "official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
EVALUATOR = PROJECT / "scripts/run_latest_swebench_official_eval.py"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def final_patch(path: Path) -> str:
    if not path.is_file():
        return ""
    patch = ""
    for row in read_jsonl(path):
        if row.get("record_type") == "finish":
            patch = str(row.get("final_patch") or "")
    return patch


def rewind_predictions(path: Path) -> dict[str, dict[str, str]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        task_id = str(row.get("task_id") or "")
        # Infrastructure/serving failures remain generation-retry work.  A
        # completed method failure with no patch is still a valid prediction.
        if task_id and not row.get("error"):
            latest[task_id] = row
    predictions: dict[str, dict[str, str]] = {}
    for task_id, row in latest.items():
        patch = ""
        for round_row in reversed(row.get("rounds") or []):
            raw = str(round_row.get("new_trajectory_path") or "")
            if not raw or raw == "(dry-run)":
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = PROJECT / candidate
            patch = final_patch(candidate)
            if patch.strip():
                break
        predictions[task_id] = {
            "instance_id": task_id,
            "model_patch": patch,
            "model_name_or_path": "qwen36-comparison-incremental",
        }
    return predictions


def direct_predictions(path: Path) -> dict[str, dict[str, str]]:
    latest = {}
    for row in read_jsonl(path):
        instance_id = str(row.get("instance_id") or "")
        if instance_id and not row.get("generation_error"):
            latest[instance_id] = {
                "instance_id": instance_id,
                "model_patch": str(row.get("model_patch") or ""),
                "model_name_or_path": str(
                    row.get("model_name_or_path") or "qwen36-comparison-incremental"
                ),
            }
    return latest


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rewind-results", type=Path)
    source.add_argument("--predictions", type=Path)
    parser.add_argument("--select", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--run-id-prefix", required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    selected = {
        str(value)
        for value in (
            json.loads(args.select.read_text())
            if args.select.suffix == ".json"
            else [line.strip() for line in args.select.read_text().splitlines() if line.strip()]
        )
    }
    inputs = args.eval_root / "_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    while True:
        available = (
            rewind_predictions(args.rewind_results)
            if args.rewind_results is not None
            else direct_predictions(args.predictions)
        )
        for instance_id in sorted(selected & set(available)):
            case_root = args.eval_root / safe_id(instance_id)
            status = case_root / "status.json"
            if status.is_file():
                try:
                    if json.loads(status.read_text()).get("status") in {"resolved", "unresolved"}:
                        continue
                except (OSError, json.JSONDecodeError):
                    pass
            stem = safe_id(instance_id)
            select_file = inputs / f"{stem}.txt"
            prediction_file = inputs / f"{stem}.jsonl"
            select_file.write_text(instance_id + "\n")
            prediction_file.write_text(json.dumps(available[instance_id]) + "\n")
            run_root = case_root / "harness"
            env = os.environ.copy()
            env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
            env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
            command = [
                str(PYTHON), str(EVALUATOR), "--dataset", args.dataset,
                "--split", "test", "--predictions", str(prediction_file),
                "--task-ids", str(select_file), "--run-id",
                f"{args.run_id_prefix}_{stem}", "--output-dir", str(run_root),
                "--workers", "1", "--timeout", "1800",
            ]
            completed = subprocess.run(command, env=env, check=False)
            status_rows = read_jsonl(run_root / "status.jsonl")
            if status_rows and status_rows[0].get("status") in {"resolved", "unresolved"}:
                case_root.mkdir(parents=True, exist_ok=True)
                status.write_text(json.dumps(status_rows[0], indent=2) + "\n")
            elif completed.returncode:
                print(f"official eval retry pending: {instance_id} rc={completed.returncode}", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
