#!/usr/bin/env python3
"""Freeze only missing/nonempty-patch Qwen3.6 L1 cases for continuation.

This changes case selection and output location only; the original L1 launcher
retains its model, frozen locator, MI/skills, redo, and validation arguments.
"""

import hashlib
import json
from pathlib import Path


BASE = Path("/root/data1/experiments/qwen36_35b_a3b_new_l1_20260921")
EVAL = Path("/root/data/mica_experiments/qwen36_lite_new_l1_cpu_official_eval_20260923")
OUT = BASE / "completion_20260930"
SOURCE = BASE / "frozen_source/unresolved.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_immutable(path: Path, value: object) -> None:
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise RuntimeError(f"refusing to change frozen selection: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def main() -> None:
    selected = json.loads(SOURCE.read_text())
    assert isinstance(selected, list) and len(selected) == len(set(selected)) == 64
    manifest = {"source": str(SOURCE), "source_sha256": digest(SOURCE), "arms": {}}
    for arm, label in (("agentracer", "agentracer"), ("llmjudge", "llm_judge")):
        prediction = next(EVAL.glob(f"*new-l1-{label}-lite-valid/predictions.jsonl"))
        prior = {}
        for line in prediction.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task = row["instance_id"]
            if task not in selected or task in prior:
                raise RuntimeError(f"unexpected or duplicate prior prediction: {arm} {task}")
            prior[task] = str(row.get("model_patch") or "")
        valid = [task for task in selected if prior.get(task, "").strip()]
        missing = [task for task in selected if not prior.get(task, "").strip()]
        assert len(valid) + len(missing) == 64
        write_immutable(OUT / f"{arm}_missing.json", missing)
        manifest["arms"][arm] = {
            "prior_predictions": str(prediction),
            "prior_sha256": digest(prediction),
            "valid_nonempty": len(valid),
            "missing_or_empty": len(missing),
            "empty_prior": [task for task in selected if task in prior and not prior[task].strip()],
            "selection_file": str(OUT / f"{arm}_missing.json"),
        }
    write_immutable(OUT / "selection_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
