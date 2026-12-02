#!/usr/bin/env python3
"""Adapt a frozen train-only entropy calibration to the new-L1 schema.

Only the calibrated entropy threshold is carried forward.  Missing signal
thresholds intentionally remain absent so the feedback composer keeps those
raw values in the audit record instead of making uncalibrated claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="swe_lite")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    row = json.loads(source.read_text(encoding="utf-8"))
    if row.get("frozen") is not True or row.get("split_role") not in {"train", "dev", "train_dev"}:
        raise RuntimeError("source entropy threshold is not frozen train/dev data")
    if int(row.get("test_observation_count") or 0) != 0:
        raise RuntimeError("held-out test observations cannot enter calibration")
    threshold = float(row["threshold"])
    phase_thresholds = {
        phase: {"entropy_threshold": threshold}
        for phase in ("explore", "edit", "test")
    }
    payload = {
        "schema_version": 2,
        "frozen": True,
        "model": args.model,
        "dataset": args.dataset,
        "calibration_split": str(row["split_role"]),
        "heldout_test_observation_count": 0,
        "phase_thresholds": phase_thresholds,
        "source_path": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_metric": row.get("metric"),
        "source_train_observation_count": row.get("train_observation_count"),
        "adaptation": (
            "entropy-only train calibration; uncalibrated MI fields remain audit-only"
        ),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    output.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(output)


if __name__ == "__main__":
    main()
