#!/usr/bin/env python3
"""Freeze the SWE-bench Verified-Mini protocol without train/test leakage.

The test set is *only* the Act-only baseline-unresolved subset of the public
50-case Verified-Mini set.  The taxonomy/skill training set is a deterministic
50-case sample from full SWE-bench Verified Act-only unresolved cases after
excluding every Verified-Mini ID (not merely the unresolved Mini IDs).

Until all 50 Mini cases have an official binary result, the command writes an
auditable provisional snapshot and refuses ``--freeze``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MINI = Path(
    "/new_disk1/jiayue_pu_data/datasets/SWE-Bench/verified-mini/"
    "test-00000-of-00001.parquet"
)
DEFAULT_LEDGER = (
    PROJECT_ROOT
    / "data/evaluation/generated_inventory_20260731/case_ledger.jsonl"
)
DEFAULT_OUT = PROJECT_ROOT / "data/splits/verified_mini_protocol_20260801"
BINARY_STATES = {"resolved", "unresolved"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_ids(ids: Iterable[str]) -> bytes:
    return ("\n".join(sorted(ids)) + "\n").encode()


def _read_ledger(path: Path) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if row.get("dataset") == "SWE-bench-Verified":
                verified[str(row["instance_id"])] = row
    return verified


def _stable_training_sample(candidates: Iterable[str], seed: str, size: int) -> list[str]:
    """Select by a salted digest so output is stable across Python versions."""
    ranked = sorted(
        candidates,
        key=lambda instance_id: (
            hashlib.sha256(f"{seed}\0{instance_id}".encode()).hexdigest(),
            instance_id,
        ),
    )
    return ranked[:size]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mini-parquet", type=Path, default=DEFAULT_MINI)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-size", type=int, default=50)
    parser.add_argument("--seed", default="mica-verified-mini-train-v1")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="require all 50 Mini cases to have official resolved/unresolved results",
    )
    args = parser.parse_args()

    if args.train_size <= 0:
        parser.error("--train-size must be positive")
    if not args.mini_parquet.is_file():
        parser.error(f"Mini parquet does not exist: {args.mini_parquet}")
    if not args.ledger.is_file():
        parser.error(f"case ledger does not exist: {args.ledger}")

    mini_df = pd.read_parquet(args.mini_parquet)
    mini_ids = [str(value) for value in mini_df["instance_id"].tolist()]
    if len(mini_ids) != 50 or len(set(mini_ids)) != 50:
        parser.error(
            f"expected 50 unique Verified-Mini IDs, got rows={len(mini_ids)} "
            f"unique={len(set(mini_ids))}"
        )

    ledger = _read_ledger(args.ledger)
    missing_from_ledger = sorted(set(mini_ids) - set(ledger))
    if missing_from_ledger:
        parser.error(f"Mini IDs absent from Verified ledger: {missing_from_ledger}")

    mini_rows = [
        {
            "instance_id": instance_id,
            "state": str(ledger[instance_id].get("state", "unknown")),
            "generated": bool(ledger[instance_id].get("generated", False)),
            "output_source": ledger[instance_id].get("output_source", ""),
            "evaluation_source": ledger[instance_id].get("evaluation_source", ""),
            "evaluation_error_cause": ledger[instance_id].get(
                "evaluation_error_cause", ""
            ),
        }
        for instance_id in mini_ids
    ]
    state_counts = Counter(row["state"] for row in mini_rows)
    test_ids = sorted(
        row["instance_id"] for row in mini_rows if row["state"] == "unresolved"
    )
    pending_ids = sorted(
        row["instance_id"] for row in mini_rows if row["state"] not in BINARY_STATES
    )

    # Exclude all 50 public Mini IDs before sampling.  This is deliberately
    # stricter than excluding only the currently unresolved Mini test subset.
    train_candidates = sorted(
        instance_id
        for instance_id, row in ledger.items()
        if row.get("state") == "unresolved" and instance_id not in set(mini_ids)
    )
    if len(train_candidates) < args.train_size:
        parser.error(
            f"only {len(train_candidates)} eligible non-Mini unresolved cases; "
            f"need {args.train_size}"
        )
    train_ids = _stable_training_sample(train_candidates, args.seed, args.train_size)
    overlap = sorted(set(train_ids) & set(mini_ids))
    if overlap:
        raise RuntimeError(f"train/Mini leakage invariant failed: {overlap}")

    binary_complete = not pending_ids
    if args.freeze and not binary_complete:
        parser.error(
            "cannot freeze: Verified-Mini has non-binary cases: "
            + ", ".join(pending_ids)
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status = "frozen" if args.freeze else "provisional"
    snapshot = {
        "schema_version": 1,
        "protocol": "mica_swebench_verified_mini_unresolved_v1",
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "MariusHobbhahn/swe-bench-verified-mini",
            "split": "test",
            "rows": 50,
            "parquet": str(args.mini_parquet.resolve()),
            "parquet_sha256": _sha256_file(args.mini_parquet),
            "all_ids_sha256": _sha256_bytes(_canonical_ids(mini_ids)),
            "ids": sorted(mini_ids),
        },
        "baseline_ledger": {
            "path": str(args.ledger.resolve()),
            "sha256": _sha256_file(args.ledger),
        },
        "mini_baseline_state_counts": dict(sorted(state_counts.items())),
        "mini_binary_complete": binary_complete,
        "test": {
            "rule": "Verified-Mini cases whose frozen Act-only official state is unresolved",
            "size": len(test_ids),
            "ids": test_ids,
            "ids_sha256": _sha256_bytes(_canonical_ids(test_ids)),
        },
        "pending_mini": {"size": len(pending_ids), "ids": pending_ids},
        "training": {
            "rule": (
                "deterministic sample from full Verified Act-only unresolved, after "
                "excluding every one of the 50 Verified-Mini IDs"
            ),
            "seed": args.seed,
            "eligible_pool_size": len(train_candidates),
            "size": len(train_ids),
            "ids": train_ids,
            "ids_sha256": _sha256_bytes(_canonical_ids(train_ids)),
        },
        "leakage_audit": {
            "train_intersection_all_mini": overlap,
            "train_intersection_test": sorted(set(train_ids) & set(test_ids)),
            "passed": not overlap and not (set(train_ids) & set(test_ids)),
        },
        "mini_case_audit": sorted(mini_rows, key=lambda row: row["instance_id"]),
    }

    stem = "frozen" if args.freeze else "provisional"
    _write_json(args.output_dir / f"protocol_{stem}.json", snapshot)
    (args.output_dir / f"test_unresolved_{stem}.txt").write_bytes(
        _canonical_ids(test_ids)
    )
    (args.output_dir / f"train50_nonmini_unresolved_{stem}.txt").write_bytes(
        _canonical_ids(train_ids)
    )
    (args.output_dir / f"mini50_all_{stem}.txt").write_bytes(_canonical_ids(mini_ids))

    print(json.dumps({
        "status": status,
        "mini_state_counts": dict(sorted(state_counts.items())),
        "test_unresolved": len(test_ids),
        "pending_mini": pending_ids,
        "training_pool": len(train_candidates),
        "training_sample": len(train_ids),
        "leakage_audit_passed": snapshot["leakage_audit"]["passed"],
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
