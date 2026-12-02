#!/usr/bin/env python3
"""Run/resume official SWE-bench Docker evaluation and emit binary statuses."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "mica_project/.venv/bin/python"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(errors="replace").splitlines()
        if line.strip()
    ]


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        return [str(value) for value in json.loads(path.read_text())]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def normalise_report(
    ids: list[str], report: dict[str, Any]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    resolved = set(report.get("resolved_ids") or [])
    unresolved = set(report.get("unresolved_ids") or [])
    # A submitted method that emits no patch is a valid method-level failure,
    # not an infrastructure error; normalize it to official unresolved.
    empty = set(report.get("empty_patch_ids") or [])
    errors = set(report.get("error_ids") or [])
    status_rows: list[dict[str, str]] = []
    for instance_id in ids:
        if instance_id in resolved:
            state = "resolved"
        elif instance_id in unresolved or instance_id in empty:
            state = "unresolved"
        else:
            state = "eval_error"
        status_rows.append({"instance_id": instance_id, "status": state})
    binary = sum(row["status"] in {"resolved", "unresolved"} for row in status_rows)
    summary = {
        "total": len(ids),
        "binary": binary,
        "resolved": sum(row["status"] == "resolved" for row in status_rows),
        "unresolved": sum(row["status"] == "unresolved" for row in status_rows),
        "eval_error": len(ids) - binary,
        "harness_error_ids": sorted(errors),
        "empty_patch_normalized_unresolved": len(empty),
    }
    return status_rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--task-ids", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    ids = read_ids(args.task_ids)
    predictions = read_jsonl(args.predictions)
    by_id = {str(row.get("instance_id")): row for row in predictions}
    if set(ids) != set(by_id):
        parser.error(
            f"prediction denominator mismatch: expected={len(ids)} got={len(by_id)}"
        )
    model_names = {str(row.get("model_name_or_path") or "") for row in predictions}
    if len(model_names) != 1 or "" in model_names:
        parser.error("predictions must contain one non-empty model_name_or_path")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("DOCKER_HOST", "unix:///tmp/xdg-run-1016-datasets/docker.sock")
    env.setdefault("XDG_RUNTIME_DIR", "/tmp/xdg-run-1016-datasets")
    command = [
        str(PYTHON),
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        args.dataset,
        "--split",
        args.split,
        "--predictions_path",
        str(args.predictions.resolve()),
        "--instance_ids",
        *ids,
        "--max_workers",
        str(args.workers),
        "--timeout",
        str(args.timeout),
        "--run_id",
        args.run_id,
        "--namespace",
        "swebench",
        "--cache_level",
        "instance",
        "--clean",
        "False",
    ]
    completed = subprocess.run(command, cwd=args.output_dir, env=env, check=False)

    model = next(iter(model_names)).replace("/", "__")
    harness_report = args.output_dir / f"{model}.{args.run_id}.json"
    if not harness_report.is_file():
        print(f"missing harness report: {harness_report}")
        return completed.returncode or 4
    report = json.loads(harness_report.read_text())
    status_rows, summary = normalise_report(ids, report)
    summary = {
        "schema_version": 1,
        "run_id": args.run_id,
        "dataset": args.dataset,
        **summary,
    }
    (args.output_dir / "status.jsonl").write_text(
        "\n".join(json.dumps(row) for row in status_rows) + "\n"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["binary"] == len(ids):
        (args.output_dir / "OFFICIAL_COMPLETE").touch()
        return 0
    return completed.returncode or 5


if __name__ == "__main__":
    raise SystemExit(main())
