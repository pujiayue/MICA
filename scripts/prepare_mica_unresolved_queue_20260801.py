#!/usr/bin/env python3
"""Freeze and export the latest MICA unresolved-only experiment queue.

The live protocol has two evaluation denominators:

* the frozen Lite test100 Act-only unresolved subset; and
* the frozen Verified-Mini50 Act-only unresolved subset.

Verified training uses exactly 50 Act-only unresolved cases sampled outside all
50 public Mini IDs.  Every exported trajectory must be backed by an official
``status.json`` record.  This script never converts an infrastructure failure
into ``unresolved`` and is safe to rerun.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "mica_project"
LEDGER = PROJECT / "data/evaluation/generated_inventory_20260731/case_ledger.jsonl"
QUEUE = Path("/new_disk1/jiayue_pu_data/mica_continuous_queue_20260801")
PROTOCOL_DIR = PROJECT / "data/splits/verified_mini_protocol_20260801"
PROTOCOL = PROTOCOL_DIR / "protocol_frozen.json"
EXPORTER = (
    ROOT
    / "openhands_swebench_lite/scripts/"
    "export_unresolved_official_history_to_mica_trajectories.py"
)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        return [str(item) for item in value]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest_ids(ids: list[str]) -> str:
    payload = "\n".join(sorted(ids)) + ("\n" if ids else "")
    return hashlib.sha256(payload.encode()).hexdigest()


def export_grouped(
    name: str,
    ids: list[str],
    rows: dict[str, dict[str, Any]],
    tasks: Path,
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    task_file = QUEUE / "mica/latest" / f"{name}.json"
    ids_file_text = QUEUE / "mica/latest" / f"{name}.txt"
    trajectory_dir = QUEUE / "mica/latest/trajectories" / name
    write_json(task_file, ids)
    ids_file_text.parent.mkdir(parents=True, exist_ok=True)
    ids_file_text.write_text("\n".join(ids) + ("\n" if ids else ""))

    # Protocol refreshes may remove a case from the unresolved denominator.
    # Quarantine such stale exports so they cannot be loaded by a later arm.
    quarantine = trajectory_dir.parent / f"invalid_not_in_{name}_20260803"
    for path in trajectory_dir.glob("*.jsonl"):
        try:
            old_task_id = str(
                json.loads(path.read_text(errors="replace").splitlines()[0])["task_id"]
            )
        except (IndexError, KeyError, json.JSONDecodeError):
            old_task_id = ""
        if old_task_id not in set(ids):
            quarantine.mkdir(parents=True, exist_ok=True)
            destination = quarantine / path.name
            if destination.exists():
                destination = quarantine / f"{path.stem}.{path.stat().st_mtime_ns}.jsonl"
            path.replace(destination)

    groups: dict[str, list[str]] = defaultdict(list)
    for instance_id in ids:
        row = rows.get(instance_id)
        if row is None:
            raise RuntimeError(f"{name}: ID absent from evidence ledger: {instance_id}")
        if row.get("state") != "unresolved":
            raise RuntimeError(
                f"{name}: non-unresolved ID cannot enter MICA queue: "
                f"{instance_id}={row.get('state')}"
            )
        source = Path(str(row.get("evaluation_source") or ""))
        if source.name != "status.json" or not source.is_file():
            raise RuntimeError(
                f"{name}: unresolved case lacks official status.json: {instance_id}"
            )
        groups[str(source.parent.parent)].append(instance_id)

    exports: list[dict[str, Any]] = []
    for index, (eval_root, group_ids) in enumerate(sorted(groups.items())):
        ids_file = QUEUE / "mica/latest/export_groups" / f"{name}.{index}.json"
        write_json(ids_file, group_ids)
        subprocess.run(
            [
                "python",
                str(EXPORTER),
                "--eval-root",
                eval_root,
                "--tasks",
                str(tasks),
                "--out-dir",
                str(trajectory_dir),
                "--ids-file",
                str(ids_file),
                "--task-file",
                str(task_file),
            ],
            cwd=ROOT,
            check=True,
        )
        exports.append({"eval_root": eval_root, "cases": len(group_ids)})

    # The exporter rewrites --task-file per source root; restore the full set.
    write_json(task_file, ids)
    exported_files: dict[str, list[Path]] = defaultdict(list)
    for path in trajectory_dir.glob("*.jsonl"):
        task_id = json.loads(path.read_text(errors="replace").splitlines()[0])["task_id"]
        exported_files[str(task_id)].append(path)
    duplicates = {
        task_id: [str(path) for path in paths]
        for task_id, paths in exported_files.items()
        if len(paths) != 1
    }
    if duplicates:
        raise RuntimeError(f"{name}: duplicate exported trajectories: {duplicates}")
    exported = set(exported_files)
    missing = sorted(set(ids) - exported)
    if missing:
        raise RuntimeError(f"{name}: missing exported trajectories: {missing}")
    unexpected = sorted(exported - set(ids))
    if unexpected:
        raise RuntimeError(f"{name}: unexpected exported trajectories: {unexpected}")
    return task_file, ids_file_text, trajectory_dir, exports


def main() -> int:
    if not PROTOCOL.is_file():
        raise SystemExit(
            f"frozen Verified-Mini protocol is missing: {PROTOCOL}; "
            "run prepare_verified_mini_protocol.py --freeze after the core binary gate"
        )
    protocol = json.loads(PROTOCOL.read_text())
    if protocol.get("status") != "frozen" or not protocol.get("mini_binary_complete"):
        raise SystemExit("Verified-Mini protocol is not a complete frozen artifact")
    if not protocol.get("leakage_audit", {}).get("passed"):
        raise SystemExit("Verified-Mini train/test leakage audit did not pass")

    subprocess.run(
        ["python", str(PROJECT / "scripts/consolidate_generated_inventory.py")],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    ledger_rows = list(read_jsonl(LEDGER))
    verified_rows = {
        str(row["instance_id"]): row
        for row in ledger_rows
        if row.get("dataset") == "SWE-bench-Verified"
    }
    lite_rows = {
        str(row["instance_id"]): row
        for row in ledger_rows
        if row.get("dataset") == "SWE-bench-Lite"
    }

    lite_split = read_ids(PROJECT / "data/splits/lite_test.json")
    lite_train_split = read_ids(PROJECT / "data/splits/lite_train.json")
    lite_ids = sorted(
        instance_id
        for instance_id in lite_split
        if lite_rows.get(instance_id, {}).get("state") == "unresolved"
    )
    lite_train_ids = sorted(
        instance_id
        for instance_id in lite_train_split
        if lite_rows.get(instance_id, {}).get("state") == "unresolved"
    )
    if set(lite_ids) & set(lite_train_split):
        raise RuntimeError("Lite train/test split overlap detected")
    mini_ids = sorted(str(value) for value in protocol["test"]["ids"])
    train_ids = sorted(str(value) for value in protocol["training"]["ids"])
    all_mini_ids = set(str(value) for value in protocol["dataset"].get("ids", []))
    if not all_mini_ids:
        all_mini_ids = set(
            read_ids(PROTOCOL_DIR / "mini50_all_frozen.txt")
        )
    if set(train_ids) & all_mini_ids:
        raise RuntimeError("Verified train50 overlaps the public Mini50")

    specs = {
        "lite_test_unresolved": (
            lite_ids,
            lite_rows,
            PROJECT / "data/swebench_lite_tasks.json",
        ),
        "lite_train_unresolved": (
            lite_train_ids,
            lite_rows,
            PROJECT / "data/swebench_lite_tasks.json",
        ),
        "verified_mini_test_unresolved": (
            mini_ids,
            verified_rows,
            PROJECT / "data/swebench_verified_tasks.json",
        ),
        "verified_train50_nonmini_unresolved": (
            train_ids,
            verified_rows,
            PROJECT / "data/swebench_verified_tasks.json",
        ),
    }
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "protocol": "latest_mica_verified_mini_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "verified_mini_protocol": str(PROTOCOL),
        "verified_mini_protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "datasets": {},
    }
    for name, (ids, rows, tasks) in specs.items():
        task_file, ids_file_text, trajectory_dir, exports = export_grouped(
            name, ids, rows, tasks
        )
        manifest["datasets"][name] = {
            "cases": len(ids),
            "ids_sha256": digest_ids(ids),
            "task_file": str(task_file),
            "ids_file": str(ids_file_text),
            "trajectory_dir": str(trajectory_dir),
            "official_eval_roots": exports,
        }

    mini_hash = manifest["datasets"]["verified_mini_test_unresolved"]["ids_sha256"]
    manifest["comparison_contract"] = {
        "act_only_source": "frozen Qwen3.6 official baseline",
        "feedback_denominator": "Act-only official unresolved only",
        "max_recovery_rounds": 3,
        "verified_mini_test_ids_sha256": mini_hash,
        "train_test_disjoint": True,
        "lite_train_test_disjoint": True,
    }
    write_json(QUEUE / "mica/latest/manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
