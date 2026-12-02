#!/usr/bin/env python3
"""Freeze the HybridGym recovery benchmark to Qwen3.6 baseline failures.

The frozen set is exactly the 1,202 unique IssueLocalize instances whose
Qwen3.6-35B-A3B official baseline status is ``unresolved``.  This is the
recovery denominator for MICA and every feedback baseline.  The manifest is
immutable after creation unless ``--verify`` is used to audit it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


EVAL_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/"
    "eval/hybridgym_issuelocalize_official"
)
OUT_DIR = Path(__file__).resolve().parents[1] / "data/splits/hybridgym_issuelocalize_1202"
IDS_PATH = OUT_DIR / "test_unresolved_qwen36_1202.txt"
MANIFEST_PATH = OUT_DIR / "manifest.json"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def collect() -> list[str]:
    ids: set[str] = set()
    for path in EVAL_ROOT.glob("*/status.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("status") == "unresolved" and row.get("instance_id"):
            ids.add(str(row["instance_id"]))
    return sorted(ids)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    ids = collect()
    if len(ids) != 1202:
        raise SystemExit(f"expected exactly 1202 unresolved IDs, found {len(ids)}")
    text = "\n".join(ids) + "\n"
    if args.verify:
        if not IDS_PATH.exists() or IDS_PATH.read_text() != text:
            raise SystemExit("frozen HybridGym ID file differs from current evidence")
        print(json.dumps({"cases": 1202, "sha256": digest(text), "verified": True}))
        return 0
    if IDS_PATH.exists() or MANIFEST_PATH.exists():
        raise SystemExit("frozen files already exist; use --verify")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IDS_PATH.write_text(text)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "HybridGym-IssueLocalize",
        "raw_dataset_rows": 64689,
        "experimental_subset": 1202,
        "selection": "Qwen3.6-35B-A3B official baseline unresolved",
        "source_eval_root": str(EVAL_ROOT),
        "ids_path": str(IDS_PATH),
        "ids_sha256": digest(text),
        "protocol": (
            "Use these exact IDs as the recovery test denominator for MICA L1/L2/L3, "
            "AgentTracer, same-model LLM-as-Judge, and AdaMAST-inspired monitor. "
            "Do not generate or evaluate remaining HybridGym instances."
        ),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
