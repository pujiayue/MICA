#!/usr/bin/env python3
"""Compose full new-L3 predictions from L2 and terminal-L1 fallback patches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(path: Path) -> list[str]:
    try:
        values = json.loads(path.read_text())
    except json.JSONDecodeError:
        values = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return [str(value) for value in values]


def predictions(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["instance_id"])] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-test", type=Path, required=True)
    parser.add_argument("--l2-predictions", type=Path, required=True)
    parser.add_argument("--l2-status-dir", type=Path, required=True)
    parser.add_argument("--fallback-predictions", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    ids = read_ids(args.all_test)
    l2 = predictions(args.l2_predictions)
    fallback = predictions(args.fallback_predictions)
    output = []
    audit = []
    for task_id in ids:
        status_path = args.l2_status_dir / f"{task_id}.json"
        status = str(json.loads(status_path.read_text()).get("status") or "")
        if status == "resolved":
            source, row = "l2_official_resolved", l2.get(task_id)
        elif status == "unresolved":
            source, row = "terminal_l1_fallback", fallback.get(task_id)
        else:
            raise RuntimeError(f"L2 status is not binary for {task_id}: {status}")
        patch = str((row or {}).get("model_patch") or "")
        if not patch.strip():
            raise RuntimeError(f"new L3 has no patch for {task_id} ({source})")
        output.append({
            "instance_id": task_id,
            "model_patch": patch,
            "model_name_or_path": args.model_name,
        })
        audit.append({
            "instance_id": task_id,
            "source": source,
            "patch_chars": len(patch),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))
    manifest = {
        "schema_version": 1,
        "method": args.model_name,
        "task_count": len(ids),
        "l2_resolved_reused": sum(row["source"] == "l2_official_resolved" for row in audit),
        "terminal_l1_fallback": sum(row["source"] == "terminal_l1_fallback" for row in audit),
        "l2_predictions_sha256": sha(args.l2_predictions),
        "fallback_predictions_sha256": sha(args.fallback_predictions),
        "output_sha256": sha(args.output),
        "rows": audit,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: manifest[key] for key in (
        "task_count", "l2_resolved_reused", "terminal_l1_fallback", "output_sha256"
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
