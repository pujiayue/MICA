#!/usr/bin/env python3
"""Open the Hybrid gate only after every full-set model/method arm is binary complete."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path("/new_disk1/jiayue_pu_data/mica_fullset_methods_20260810")
QUEUE = Path("/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801")
GATE = QUEUE / "gate/verified_lite_gaia_all_models_methods_complete"
REPORT = QUEUE / "gate/verified_lite_gaia_fullset_audit.json"

MODELS = ["qwen36_35b_a3b", "qwen35_9b"]
METHODS = ["act_only", "agenttracer_v2", "llm_as_judge", "adamast_inspired", "mica_l1", "mica_l2", "mica_l3"]
DATASETS = {"swe_verified": 500, "swe_lite": 300, "gaia_validation": 165}
CASE_LEDGER = Path(
    "/new_disk1/jiayue_pu_data/code_ready/data/evaluation/"
    "generated_inventory_20260731/case_ledger.jsonl"
)
Q35 = Path("/new_disk1/jiayue_pu_data/qwen35_9b_full_baseline_20260801")
PROTOCOL = Path(
    "/new_disk1/jiayue_pu_data/code_ready/data/splits/"
    "fullset_method_protocol_20260810"
)


def read_statuses(path: Path) -> dict[str, str]:
    rows = {}
    if not path.is_file():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        instance_id = str(row.get("instance_id") or row.get("task_id") or "")
        status = str(row.get("status") or "")
        if instance_id and status in {"resolved", "unresolved"}:
            rows[instance_id] = status
    return rows


def write_statuses(path: Path, statuses: dict[str, str], source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(
            json.dumps(
                {"instance_id": instance_id, "status": status, "source": source},
                sort_keys=True,
            )
            + "\n"
            for instance_id, status in sorted(statuses.items())
        )
    )
    os.replace(temporary, path)


def selected_ids(name: str) -> set[str]:
    path = PROTOCOL / name
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def sync_act_only_statuses() -> None:
    """Materialize only genuine binary baseline evidence into the 42-arm tree."""
    q36_by_dataset = {
        "SWE-bench-Verified": {},
        "SWE-bench-Lite": {},
        "GAIA-validation": {},
    }
    if CASE_LEDGER.is_file():
        for line in CASE_LEDGER.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            dataset = str(row.get("dataset") or "")
            # SWE rows expose official_state separately because their
            # scheduling ledger once allowed assumed-resolved overrides.
            # GAIA exact-reference rows are already binary and store it in
            # state directly.
            status = str(
                row.get("official_state")
                or (row.get("state") if dataset == "GAIA-validation" else "")
                or ""
            )
            instance_id = str(row.get("instance_id") or "")
            if dataset in q36_by_dataset and status in {"resolved", "unresolved"} and instance_id:
                q36_by_dataset[dataset][instance_id] = status
    q36_names = {
        "SWE-bench-Verified": "swe_verified",
        "SWE-bench-Lite": "swe_lite",
        "GAIA-validation": "gaia_validation",
    }
    for dataset, statuses in q36_by_dataset.items():
        write_statuses(
            ROOT / "qwen36_35b_a3b/act_only" / q36_names[dataset] / "official/status.jsonl",
            statuses,
            "strict official baseline inventory (assumed-resolved excluded)",
        )

    q35_sources = {
        "swe_verified": (
            Q35 / "eval/verified_official",
            selected_ids("swe_verified_full500.txt"),
        ),
        "swe_lite": (
            Q35 / "eval/lite_official",
            selected_ids("swe_lite_full300.txt"),
        ),
    }
    for dataset, (eval_root, allowed) in q35_sources.items():
        statuses: dict[str, str] = {}
        for status_path in eval_root.glob("*/status.json"):
            try:
                row = json.loads(status_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            instance_id = str(row.get("instance_id") or "")
            status = str(row.get("status") or "")
            if instance_id in allowed and status in {"resolved", "unresolved"}:
                statuses[instance_id] = status
        write_statuses(
            ROOT / "qwen35_9b/act_only" / dataset / "official/status.jsonl",
            statuses,
            "Qwen3.5 strict official evaluator",
        )

    allowed_gaia = selected_ids("gaia_validation_full165.txt")
    gaia: dict[str, str] = {}
    judge_path = Q35 / "eval/gaia_judge/results.jsonl"
    if judge_path.is_file():
        for line in judge_path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            instance_id = str(
                row.get("instance_id") or row.get("task_id") or row.get("id") or ""
            )
            if instance_id not in allowed_gaia:
                continue
            if row.get("resolved") is True:
                gaia[instance_id] = "resolved"
            elif row.get("resolved") is False:
                gaia[instance_id] = "unresolved"
    write_statuses(
        ROOT / "qwen35_9b/act_only/gaia_validation/official/status.jsonl",
        gaia,
        "Qwen3.5 GAIA local Judge",
    )


def main() -> int:
    sync_act_only_statuses()
    arms = []
    complete = True
    for model in MODELS:
        for method in METHODS:
            for dataset, expected in DATASETS.items():
                method_dir = {
                    "agenttracer_v2": "agenttracer",
                    "llm_as_judge": "llm_judge",
                }.get(method, method)
                path = ROOT / model / method_dir / dataset / "official/status.jsonl"
                statuses = read_statuses(path)
                ok = len(statuses) == expected
                complete &= ok
                arms.append({
                    "model": model, "method": method, "dataset": dataset,
                    "binary": len(statuses), "expected": expected,
                    "complete": ok, "path": str(path),
                })
    report = {"schema_version": 1, "complete": complete, "arms": arms}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    if complete:
        GATE.write_text("ready\n")
    elif GATE.exists():
        GATE.unlink()
    print(json.dumps({"complete": complete, "complete_arms": sum(a["complete"] for a in arms), "total_arms": len(arms)}))
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
