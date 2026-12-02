#!/usr/bin/env python3
"""Freeze audited SWE-bench predictions for three model comparison arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object row in {path}")
        rows.append(value)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_predictions(path: Path, ids: list[str], model: str) -> dict[str, Any]:
    rows = read_jsonl(path)
    row_ids = [str(row.get("instance_id") or "") for row in rows]
    if row_ids != ids or len(set(row_ids)) != len(ids):
        raise ValueError(f"ordered prediction denominator mismatch: {path}")
    names = {str(row.get("model_name_or_path") or "") for row in rows}
    if names != {model}:
        raise ValueError(f"model identity mismatch in {path}: {sorted(names)}")
    return {
        "model_name_or_path": model,
        "instances": len(rows),
        "nonempty_patches": sum(
            bool(str(row.get("model_patch") or "").strip()) for row in rows
        ),
        "predictions": str(path),
        "predictions_sha256": sha256(path),
    }


def export_rewind(
    exporter: Path,
    results: Path,
    task_ids: Path,
    output_root: Path,
    model: str,
) -> None:
    model_root = output_root / model
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            "--results",
            str(results),
            "--task-ids",
            str(task_ids),
            "--output",
            str(model_root / "predictions.jsonl"),
            "--manifest",
            str(model_root / "provenance.jsonl"),
            "--model-name",
            model,
        ],
        check=True,
    )


def export_adamast(
    source: Path, task_ids: list[str], output_root: Path, model: str
) -> None:
    rows = read_jsonl(source)
    by_id = {str(row.get("instance_id") or ""): row for row in rows}
    if set(by_id) != set(task_ids) or len(rows) != len(task_ids):
        raise ValueError("AdaMAST prediction denominator mismatch")
    target_root = output_root / model
    target_root.mkdir(parents=True, exist_ok=True)
    prediction_rows: list[dict[str, str]] = []
    provenance_rows: list[dict[str, Any]] = []
    for instance_id in task_ids:
        patch = str(by_id[instance_id].get("model_patch") or "")
        prediction_rows.append(
            {
                "instance_id": instance_id,
                "model_patch": patch,
                "model_name_or_path": model,
            }
        )
        provenance_rows.append(
            {
                "instance_id": instance_id,
                "source": str(source),
                "source_model_name_or_path": str(
                    by_id[instance_id].get("model_name_or_path") or ""
                ),
                "patch_chars": len(patch),
            }
        )
    (target_root / "predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in prediction_rows)
        + "\n"
    )
    (target_root / "provenance.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in provenance_rows)
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-ids", required=True, type=Path)
    parser.add_argument("--agent-results", required=True, type=Path)
    parser.add_argument("--judge-results", required=True, type=Path)
    parser.add_argument("--adamast-predictions", required=True, type=Path)
    parser.add_argument("--exporter", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model-prefix", default="gptoss20b")
    parser.add_argument("--expected", type=int, default=106)
    parser.add_argument(
        "--subset-label",
        default="frozen GPTOSS baseline-official-unresolved test subset",
    )
    args = parser.parse_args()

    models = {
        "agenttracer": f"{args.model_prefix}-agenttracer-v2-test{args.expected}",
        "judge": f"{args.model_prefix}-llm-as-judge-test{args.expected}",
        "adamast": f"{args.model_prefix}-adamast-inspired-test{args.expected}",
    }

    ids_value = json.loads(args.task_ids.read_text())
    if not isinstance(ids_value, list):
        raise ValueError("task IDs must be a JSON list")
    ids = [str(value) for value in ids_value]
    if len(ids) != args.expected or len(ids) != len(set(ids)):
        raise ValueError(
            f"expected frozen {args.expected} unique IDs, got {len(ids)}"
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    export_rewind(
        args.exporter,
        args.agent_results,
        args.task_ids,
        args.output_root,
        models["agenttracer"],
    )
    export_rewind(
        args.exporter,
        args.judge_results,
        args.task_ids,
        args.output_root,
        models["judge"],
    )
    export_adamast(
        args.adamast_predictions, ids, args.output_root, models["adamast"]
    )

    summaries = []
    for model in models.values():
        summaries.append(
            validate_predictions(args.output_root / model / "predictions.jsonl", ids, model)
        )
    manifest = {
        "schema_version": 1,
        "dataset": "SWE-bench_Lite",
        "subset": args.subset_label,
        "instances_per_method": len(ids),
        "task_ids": str(args.task_ids),
        "task_ids_sha256": sha256(args.task_ids),
        "methods": summaries,
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
