#!/usr/bin/env python3
"""Freeze oracle-best(v3,v4) and select only both-officially-failed cases.

The best-of result uses held-out official labels and is a retrospective union,
not a deployable single-run method. Cases missing either official label stay
pending, never silently enter the v5 retry list.
"""

import argparse
import hashlib
import json
from pathlib import Path


def official_status(root: Path, arm: str) -> dict[str, str]:
    overview = json.loads((root / "overview.json").read_text())
    entry = overview["arms"][arm]
    directory = Path(entry["eval_root"]) / "models" / entry["model"] / "status"
    if not directory.is_dir():
        return {}
    return {
        path.stem: str(json.loads(path.read_text()).get("status") or "")
        for path in directory.glob("*.json")
    }


def official_predictions(root: Path, arm: str) -> dict[str, str]:
    entry = json.loads((root / "overview.json").read_text())["arms"][arm]
    path = Path(entry["predictions_root"]) / entry["model"] / "predictions.jsonl"
    return {
        row["instance_id"]: str(row.get("model_patch") or "")
        for line in path.read_text().splitlines()
        if line.strip()
        for row in (json.loads(line),)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True, type=Path)
    parser.add_argument("--v4-root", required=True, type=Path, action="append")
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    overview = {"reporting_label": "oracle_best_of_v3_v4_retrospective",
                "v3_eval_root": str(args.v3_root),
                "v4_eval_roots": [str(path) for path in args.v4_root],
                "arms": {}}
    for arm in ("agentracer", "llmjudge"):
        v3 = official_status(args.v3_root, arm)
        v3_patches = official_predictions(args.v3_root, arm)
        v4: dict[str, str] = {}
        v4_patches: dict[str, str] = {}
        for root in args.v4_root:
            patch_rows = official_predictions(root, arm)
            for instance_id, state in official_status(root, arm).items():
                if instance_id in v4 and v4[instance_id] != state:
                    raise AssertionError(f"conflicting v4 labels: {arm} {instance_id}")
                if instance_id in v4_patches and v4_patches[instance_id] != patch_rows[instance_id]:
                    raise AssertionError(f"conflicting v4 patches: {arm} {instance_id}")
                v4[instance_id] = state
                v4_patches[instance_id] = patch_rows[instance_id]
        frozen = [
            json.loads(line)["instance_id"]
            for line in (args.v3_root / arm / "pinned_cases.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if len(frozen) != len(set(frozen)):
            raise AssertionError(f"duplicate v3 case: {arm}")
        records = []
        both_failed = []
        pending = []
        best_resolved = []
        best_predictions = []
        for instance_id in frozen:
            a, b = v3.get(instance_id), v4.get(instance_id)
            if a not in {"resolved", "unresolved"}:
                raise AssertionError(f"v3 lacks binary official label: {arm} {instance_id}")
            if a == "resolved":
                outcome, source = "resolved", "v3"
            elif b == "resolved":
                outcome, source = "resolved", "v4"
            elif b == "unresolved":
                outcome, source = "unresolved", "both_failed"
                both_failed.append(instance_id)
            else:
                outcome, source = "pending", "awaiting_v4_official"
                pending.append(instance_id)
            if outcome == "resolved":
                best_resolved.append(instance_id)
                patch = (v3_patches if source == "v3" else v4_patches).get(instance_id, "")
                if not patch.strip():
                    raise AssertionError(f"officially resolved case lacks patch: {arm} {instance_id}")
                best_predictions.append({
                    "instance_id": instance_id,
                    "model_name_or_path": f"oracle_best_v3_v4_qwen35_9b_l1_{arm}",
                    "model_patch": patch,
                    "selected_source": source,
                    "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                })
            records.append({"instance_id": instance_id, "v3_official": a,
                            "v4_official": b, "oracle_best_status": outcome,
                            "selected_source": source})
        if set(both_failed) & set(best_resolved):
            raise AssertionError(f"v5 selection contains a prior success: {arm}")
        output = args.output_root / arm
        output.mkdir(parents=True, exist_ok=True)
        (output / "selected_both_failed.json").write_text(
            json.dumps(sorted(both_failed), indent=2) + "\n"
        )
        (output / "inherited_best_resolved.json").write_text(
            json.dumps(sorted(best_resolved), indent=2) + "\n"
        )
        (output / "pending_v4_eval.json").write_text(
            json.dumps(sorted(pending), indent=2) + "\n"
        )
        (output / "oracle_best_case_ledger.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
        (output / "oracle_best_resolved_predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in best_predictions)
        )
        overview["arms"][arm] = {
            "v3_snapshot_cases": len(frozen),
            "oracle_best_resolved": len(best_resolved),
            "v5_selected_both_failed": len(both_failed),
            "pending_v4_official": len(pending),
        }
    (args.output_root / "selection_manifest.json").write_text(
        json.dumps(overview, indent=2) + "\n"
    )
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
