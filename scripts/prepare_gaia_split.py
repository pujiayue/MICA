#!/usr/bin/env python3
"""Create deterministic, level-stratified GAIA train/dev/test ID files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def bucket(instance_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="GAIA validation JSON/JSONL")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.input.suffix == ".parquet":
        rows = pd.read_parquet(args.input).to_dict("records")
    else:
        text = args.input.read_text(encoding="utf-8")
        rows: list[dict[str, Any]] = (
            json.loads(text)
            if args.input.suffix == ".json"
            else [json.loads(line) for line in text.splitlines() if line.strip()]
        )
    splits: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    for row in rows:
        instance_id = str(row.get("task_id") or row.get("instance_id") or "")
        if not instance_id:
            raise ValueError("row lacks task_id/instance_id")
        value = bucket(instance_id, args.seed)
        split = "train" if value < 60 else "dev" if value < 80 else "test"
        splits[split].append(instance_id)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        ids.sort()
        (args.out_dir / f"gaia_{name}.txt").write_text("\n".join(ids) + "\n")
    manifest = {"seed": args.seed, "source": str(args.input), "counts": {k: len(v) for k, v in splits.items()}}
    (args.out_dir / "gaia_split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
