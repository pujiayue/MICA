#!/usr/bin/env python3
"""Freeze the paired pure-method official successes as the v5 retention gate."""

import json
from pathlib import Path


PURE = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b"
    "/official_eval/evaluation/models"
)
LOCALIZATIONS = Path(
    "/root/data/mica_experiments/yingboyun_qwen35_9b_new_l1_20260919"
    "/frozen_localizations"
)
ROOT = Path("/root/data1/experiments/qwen35_9b_l1_v5_pure_success_gate_20260924")
MODELS = {
    "agentracer": "qwen35-9b-agenttracer-v2-test90",
    "llmjudge": "qwen35-9b-llm-as-judge-test90",
}


def main() -> None:
    manifest = {"purpose": "pre-full-run pure-method-success retention gate", "arms": {}}
    for arm, model in MODELS.items():
        status_dir = PURE / model / "status"
        states = {
            path.stem: json.loads(path.read_text())["status"]
            for path in status_dir.glob("*.json")
        }
        if len(states) != 90 or set(states.values()) - {"resolved", "unresolved"}:
            raise RuntimeError(f"pure {arm} official test90 is not fully binary")
        selected = sorted(k for k, value in states.items() if value == "resolved")
        localization_ids = {
            str(row.get("task_id") or row.get("instance_id"))
            for line in (LOCALIZATIONS / f"{arm}.jsonl").read_text().splitlines()
            if line.strip()
            for row in (json.loads(line),)
        }
        missing = set(selected) - localization_ids
        if missing:
            raise RuntimeError(f"missing frozen pure localization: {arm}: {sorted(missing)}")
        output = ROOT / arm
        output.mkdir(parents=True, exist_ok=True)
        path = output / "pure_success_gate_ids.json"
        if path.exists() and json.loads(path.read_text()) != selected:
            raise RuntimeError(f"gate is already frozen to a different selection: {path}")
        path.write_text(json.dumps(selected, indent=2) + "\n")
        manifest["arms"][arm] = {
            "pure_official_model": model,
            "pure_official_cases": 90,
            "gate_cases": len(selected),
            "gate_ids": selected,
            "frozen_localizations_present": True,
        }
    (ROOT / "gate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({arm: row["gate_cases"] for arm, row in manifest["arms"].items()}))


if __name__ == "__main__":
    main()
