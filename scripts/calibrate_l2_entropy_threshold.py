#!/usr/bin/env python3
"""Freeze the formal-L2 entropy gate using labeled train observations only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def f1_at(rows: list[dict], threshold: float) -> tuple[float, int, int, int]:
    tp = fp = fn = 0
    for row in rows:
        predicted = float(row["entropy_norm"]) >= threshold
        target = bool(row["is_error_step"])
        tp += predicted and target
        fp += predicted and not target
        fn += (not predicted) and target
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, tp, fp, fn


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", required=True)
    parser.add_argument("--train-ids", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    observations = Path(args.observations)
    train_file = Path(args.train_ids)
    output = Path(args.output)
    rows = load_rows(observations)
    train_ids = {
        line.strip() for line in train_file.read_text().splitlines() if line.strip()
    }
    if not rows or not train_ids:
        raise SystemExit("empty observations or train split")
    required = {"task_id", "entropy_norm", "is_error_step"}
    if any(not required.issubset(row) for row in rows):
        raise SystemExit(f"each row must contain {sorted(required)}")
    unexpected = sorted({str(row["task_id"]) for row in rows} - train_ids)
    if unexpected:
        raise SystemExit(
            "calibration contains non-train IDs: " + ",".join(unexpected[:20])
        )
    if not any(bool(row["is_error_step"]) for row in rows):
        raise SystemExit("calibration requires positive error-step labels")
    if not any(not bool(row["is_error_step"]) for row in rows):
        raise SystemExit("calibration requires negative step labels")

    candidates = sorted({float(row["entropy_norm"]) for row in rows})
    scored = [(f1_at(rows, threshold), threshold) for threshold in candidates]
    # Deterministic tie-break: higher F1, then higher precision (smaller FP),
    # then lower threshold (higher recall).
    (f1, tp, fp, fn), threshold = max(
        scored, key=lambda item: (item[0][0], -item[0][2], -item[1])
    )
    train_payload = "\n".join(sorted(train_ids)) + "\n"
    manifest = {
        "schema_version": 1,
        "frozen": True,
        "split_role": "train",
        "metric": "topk_normalized_entropy",
        "selection_rule": "maximize_F1_then_minimize_FP_then_maximize_recall",
        "threshold": threshold,
        "train_observation_count": len(rows),
        "test_observation_count": 0,
        "positive_count": sum(bool(row["is_error_step"]) for row in rows),
        "negative_count": sum(not bool(row["is_error_step"]) for row in rows),
        "train_ids_sha256": hashlib.sha256(train_payload.encode()).hexdigest(),
        "observations_sha256": hashlib.sha256(observations.read_bytes()).hexdigest(),
        "train_f1": f1,
        "train_tp": tp,
        "train_fp": fp,
        "train_fn": fn,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, output)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
