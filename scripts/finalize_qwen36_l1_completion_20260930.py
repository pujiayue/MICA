#!/usr/bin/env python3
"""Merge untouched prior patches with missing-only L1 continuations for 64-case eval."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = Path("/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921")
OUT = BASE / "completion_20260930"
SOURCE = BASE / "frozen_source/unresolved.json"
EXPORT = Path("/root/MICA/code_ready/scripts/export_latest_rewind_predictions.py")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> dict[str, dict]:
    result = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = row["instance_id"]
        if task in result:
            raise RuntimeError(f"duplicate prediction: {path} {task}")
        result[task] = row
    return result


def main() -> None:
    selected = json.loads(SOURCE.read_text())
    assert len(selected) == len(set(selected)) == 64
    frozen = json.loads((OUT / "selection_manifest.json").read_text())
    if frozen["source_sha256"] != sha(SOURCE):
        raise RuntimeError("frozen selection changed")
    for arm in ("agentracer", "llmjudge"):
        meta = frozen["arms"][arm]
        prior_path = Path(meta["prior_predictions"])
        if meta["prior_sha256"] != sha(prior_path):
            raise RuntimeError(f"prior predictions changed: {arm}")
        missing_path = Path(meta["selection_file"])
        missing = json.loads(missing_path.read_text())
        prior = rows(prior_path)
        model = f"qwen36-35b-a3b-new-l1-{arm}-test64-completed"
        generated = Path(os.environ.get("MICA_L1_MERGED_ROOT", str(OUT))) / arm / "generation/results.jsonl"
        new_path = OUT / arm / "missing_predictions.jsonl"
        provenance = OUT / arm / "missing_provenance.jsonl"
        subprocess.run(
            [sys.executable, str(EXPORT), "--results", str(generated),
             "--task-ids", str(missing_path), "--output", str(new_path),
             "--manifest", str(provenance), "--model-name", model,
             "--require-nonempty-patches"],
            check=True,
        )
        new = rows(new_path)
        if set(new) != set(missing):
            raise RuntimeError(f"missing-only export incomplete: {arm}")
        output = OUT / "predictions" / model / "predictions.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        merged = []
        audit = []
        for task in selected:
            old_patch = str(prior.get(task, {}).get("model_patch") or "")
            source = "prior_valid" if old_patch.strip() else "completion_20260930"
            patch = old_patch if old_patch.strip() else str(new[task]["model_patch"])
            if not patch.strip():
                raise RuntimeError(f"empty patch after completion: {arm} {task}")
            merged.append({"instance_id": task, "model_patch": patch,
                           "model_name_or_path": model})
            audit.append({"instance_id": task, "source": source,
                          "patch_sha256": hashlib.sha256(patch.encode()).hexdigest()})
        output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged))
        (output.parent / "provenance.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit)
        )
        print(json.dumps({"arm": arm, "total": len(merged),
                          "prior_valid": len(merged) - len(missing),
                          "new_nonempty": len(missing), "output": str(output)}))


if __name__ == "__main__":
    main()
