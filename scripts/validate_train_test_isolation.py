#!/usr/bin/env python3
"""Fail closed when a training task selection overlaps held-out test IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"expected JSON list: {path}")
        values = [str(value) for value in payload]
    else:
        values = [value.strip() for value in path.read_text().splitlines() if value.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate IDs in {path}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--test-ids", type=Path, required=True)
    parser.add_argument("--selected-training-ids", type=Path)
    parser.add_argument("--expect-train-count", type=int)
    parser.add_argument("--expect-test-count", type=int)
    args = parser.parse_args()

    train = _read_ids(args.train_ids)
    test = _read_ids(args.test_ids)
    selected = (
        _read_ids(args.selected_training_ids)
        if args.selected_training_ids else train
    )
    overlap = sorted(set(train) & set(test))
    selected_outside = sorted(set(selected) - set(train))
    selected_test = sorted(set(selected) & set(test))
    errors = []
    if args.expect_train_count is not None and len(train) != args.expect_train_count:
        errors.append(f"train_count={len(train)} expected={args.expect_train_count}")
    if args.expect_test_count is not None and len(test) != args.expect_test_count:
        errors.append(f"test_count={len(test)} expected={args.expect_test_count}")
    if overlap:
        errors.append(f"train_test_overlap={overlap}")
    if selected_outside:
        errors.append(f"selected_outside_train={selected_outside}")
    if selected_test:
        errors.append(f"selected_test_overlap={selected_test}")
    if errors:
        raise SystemExit("TRAIN_TEST_ISOLATION_FAILED: " + "; ".join(errors))

    report = {
        "valid": True,
        "train_count": len(train),
        "test_count": len(test),
        "selected_training_count": len(selected),
        "overlap": 0,
        "train_sha256": hashlib.sha256(args.train_ids.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(args.test_ids.read_bytes()).hexdigest(),
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
