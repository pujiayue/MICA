#!/usr/bin/env python3
"""Pair pure outcomes with inherited v3 plus official v4-on-v3-failure evals."""

import argparse
import json
from pathlib import Path


def statuses(root: Path, arm: str) -> dict[str, str]:
    overview = json.loads((root / "overview.json").read_text())
    info = overview["arms"][arm]
    folder = Path(info["eval_root"]) / "models" / info["model"] / "status"
    if not folder.is_dir():
        return {}
    return {
        path.stem: str(json.loads(path.read_text()).get("status") or "")
        for path in folder.glob("*.json")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", required=True, type=Path)
    parser.add_argument("--v4-root", required=True, type=Path, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {}
    for arm in ("agentracer", "llmjudge"):
        pinned = {
            row["instance_id"]: row
            for line in (args.v3_root / arm / "pinned_cases.jsonl").read_text().splitlines()
            if line.strip()
            for row in (json.loads(line),)
        }
        v3 = statuses(args.v3_root, arm)
        v4 = {}
        for root in args.v4_root:
            for instance_id, outcome in statuses(root, arm).items():
                if instance_id not in pinned or v3.get(instance_id) != "unresolved":
                    raise AssertionError(f"v4 case not v3-official-failed: {arm} {instance_id}")
                if instance_id in v4 and v4[instance_id] != outcome:
                    raise AssertionError(f"conflicting v4 official statuses: {arm} {instance_id}")
                v4[instance_id] = outcome
        cells = {key: [] for key in (
            "retained", "regressed", "new_recovery", "still_unresolved",
            "pending_v4", "eval_error", "inherited_v3_resolved",
        )}
        for instance_id, item in pinned.items():
            baseline = item["pure_status"]
            if v3.get(instance_id) == "resolved":
                combined = "resolved"
                cells["inherited_v3_resolved"].append(instance_id)
            elif v3.get(instance_id) == "unresolved":
                combined = v4.get(instance_id, "pending")
            else:
                raise AssertionError(f"v3 result is not binary: {arm} {instance_id}")
            if combined in {"pending", "running", ""}:
                cells["pending_v4"].append(instance_id)
            elif combined == "eval_error":
                cells["eval_error"].append(instance_id)
            elif baseline == "resolved" and combined == "resolved":
                cells["retained"].append(instance_id)
            elif baseline == "resolved" and combined == "unresolved":
                cells["regressed"].append(instance_id)
            elif baseline == "unresolved" and combined == "resolved":
                cells["new_recovery"].append(instance_id)
            elif baseline == "unresolved" and combined == "unresolved":
                cells["still_unresolved"].append(instance_id)
            else:
                raise AssertionError(f"unexpected combined status: {arm} {instance_id} {combined}")
        report[arm] = {
            "v3_snapshot_cases": len(pinned),
            "pure_resolved": sum(row["pure_status"] == "resolved" for row in pinned.values()),
            "v4_official_binary": sum(s in {"resolved", "unresolved"} for s in v4.values()),
            **{key: len(ids) for key, ids in cells.items()},
            "net_gain_on_decided_cases": len(cells["new_recovery"]) - len(cells["regressed"]),
            "case_ids": cells,
        }
    report["full_v4_gate_pass"] = all(
        row["regressed"] == 0
        and row["retained"] == row["pure_resolved"]
        and row["new_recovery"] > 0
        and row["eval_error"] == 0
        for arm, row in report.items() if arm in {"agentracer", "llmjudge"}
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
