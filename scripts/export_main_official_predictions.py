#!/usr/bin/env python3
"""Export main MICA experiment patches as SWE-bench official predictions.

This is a record-first exporter.  Some older Phase-B result files contain only
task_id/success and do not store trajectory ids.  For those runs we recover
patches from trajectory files using explicit run time windows and write a
manifest row for every task describing exactly how the patch was found.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class LocalRunSpec:
    name: str
    results: Path
    success_key: str
    start: datetime
    end: datetime
    denominator: str = "tasks"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(errors="ignore").splitlines()
        if line.strip()
    ]


def parse_dt(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def finish_record(path: Path) -> dict | None:
    finish = None
    try:
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_type") == "finish":
                finish = rec
    except Exception:
        return None
    return finish


def successful_patch_from_trajectory(path: Path) -> tuple[str, str] | None:
    finish = finish_record(path)
    if not finish or not finish.get("success"):
        return None
    patch = finish.get("final_patch") or ""
    if not patch.strip():
        return None
    return patch, str(path)


def find_act_patch(task_id: str, start: datetime, end: datetime) -> tuple[str, str, str] | None:
    candidates: list[tuple[datetime, Path, str]] = []
    for path in (PROJECT_ROOT / "data" / "trajectories" / "test").glob(f"{task_id}_*.jsonl"):
        try:
            first = json.loads(path.read_text(errors="ignore").splitlines()[0])
        except Exception:
            continue
        if first.get("record_type") != "meta" or first.get("task_id") != task_id:
            continue
        started = parse_dt(first.get("started_at", ""))
        if started is None or not (start <= started <= end):
            continue
        found = successful_patch_from_trajectory(path)
        if found:
            patch, source = found
            candidates.append((started, path, patch))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    started, path, patch = candidates[-1]
    return patch, str(path), started.isoformat()


def export_local_run(spec: LocalRunSpec, tasks: list[str], out_dir: Path) -> None:
    rows = read_jsonl(spec.results)
    by_task = {row["task_id"]: row for row in rows if "task_id" in row}
    predictions = []
    manifest = []

    for task_id in tasks:
        row = by_task.get(task_id)
        patch = ""
        source = "empty_not_in_results"
        source_path = ""
        matched_started_at = ""
        local_success = False

        if row is not None:
            local_success = bool(row.get(spec.success_key))
            source = "empty_local_failed"
            if local_success:
                found = find_act_patch(task_id, spec.start, spec.end)
                if found:
                    patch, source_path, matched_started_at = found
                    source = "act_trajectory_time_window"
                else:
                    source = "missing_success_patch"

        predictions.append(
            {
                "instance_id": task_id,
                "model_patch": patch,
                "model_name_or_path": f"mica-{spec.name}",
            }
        )
        manifest.append(
            {
                "instance_id": task_id,
                "source": source,
                "source_path": source_path,
                "matched_started_at": matched_started_at,
                "local_success": local_success,
                "patch_chars": len(patch),
                "result_present": row is not None,
            }
        )

    pred_path = out_dir / f"{spec.name}_predictions.jsonl"
    manifest_path = out_dir / f"{spec.name}_manifest.jsonl"
    pred_path.write_text("\n".join(json.dumps(x) for x in predictions) + "\n")
    manifest_path.write_text("\n".join(json.dumps(x) for x in manifest) + "\n")
    print(
        f"{spec.name}: rows={len(rows)} predictions={len(predictions)} "
        f"patches={sum(1 for x in manifest if x['patch_chars'] > 0)} "
        f"local_success={sum(1 for x in manifest if x['local_success'])}"
    )
    print(f"  predictions: {pred_path}")
    print(f"  manifest   : {manifest_path}")


def export_rewind_run(name: str, results: Path, tasks: list[str], out_dir: Path) -> None:
    rows = read_jsonl(results)
    by_task = {row["task_id"]: row for row in rows if "task_id" in row}
    predictions = []
    manifest = []

    for task_id in tasks:
        row = by_task.get(task_id)
        patch = ""
        source = "empty_not_in_results"
        source_path = ""
        local_success = False
        if row is not None:
            local_success = bool(row.get("final_success"))
            source = "empty_local_failed"
            rounds = row.get("rounds") or []
            for round_row in reversed(rounds):
                if not round_row.get("rewind_success"):
                    continue
                rel = round_row.get("new_trajectory_path") or ""
                path = PROJECT_ROOT / rel
                found = successful_patch_from_trajectory(path)
                if found:
                    patch, source_path = found
                    source = "rewind_trajectory"
                    break
            if local_success and not patch.strip():
                source = "missing_success_patch"

        predictions.append(
            {
                "instance_id": task_id,
                "model_patch": patch,
                "model_name_or_path": f"mica-{name}",
            }
        )
        manifest.append(
            {
                "instance_id": task_id,
                "source": source,
                "source_path": source_path,
                "local_success": local_success,
                "patch_chars": len(patch),
                "result_present": row is not None,
            }
        )

    pred_path = out_dir / f"{name}_predictions.jsonl"
    manifest_path = out_dir / f"{name}_manifest.jsonl"
    pred_path.write_text("\n".join(json.dumps(x) for x in predictions) + "\n")
    manifest_path.write_text("\n".join(json.dumps(x) for x in manifest) + "\n")
    print(
        f"{name}: rows={len(rows)} predictions={len(predictions)} "
        f"patches={sum(1 for x in manifest if x['patch_chars'] > 0)} "
        f"local_success={sum(1 for x in manifest if x['local_success'])}"
    )
    print(f"  predictions: {pred_path}")
    print(f"  manifest   : {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_data = json.loads((PROJECT_ROOT / "data" / "swebench_lite_tasks.json").read_text())
    tasks = [row["instance_id"] if isinstance(row, dict) else str(row) for row in tasks_data]

    existing = PROJECT_ROOT / "data/evaluation/e64_official_harness_full_20260624/predictions"
    for name in ("qwen", "deepseek"):
        for suffix in ("predictions.jsonl", "manifest.jsonl"):
            src = existing / f"{name}_{suffix}"
            if src.exists():
                shutil.copy2(src, out_dir / src.name)
                print(f"copied {src} -> {out_dir / src.name}")

    local_specs = [
        LocalRunSpec(
            name="baseline",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/baseline_swebench300_20260615_045343/results.jsonl",
            success_key="success",
            start=datetime(2026, 6, 15, 4, 53, 0),
            end=datetime(2026, 6, 16, 11, 0, 0),
        ),
        LocalRunSpec(
            name="l2_step",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/l2_swebench300_20260614_125341/results.jsonl",
            success_key="success",
            start=datetime(2026, 6, 14, 20, 53, 0),
            end=datetime(2026, 6, 16, 1, 26, 0),
        ),
        LocalRunSpec(
            name="l3_preonly",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/l3preonly_swebench300_20260615_045343/results.jsonl",
            success_key="success",
            start=datetime(2026, 6, 15, 4, 53, 0),
            end=datetime(2026, 6, 16, 11, 0, 0),
        ),
        LocalRunSpec(
            name="l2_l3",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/l3_swebench300_20260614_213039/results.jsonl",
            success_key="success",
            start=datetime(2026, 6, 15, 5, 31, 0),
            end=datetime(2026, 6, 16, 10, 50, 0),
        ),
    ]
    for spec in local_specs:
        export_local_run(spec, tasks, out_dir)

    export_rewind_run(
        "e70_stepwise",
        PROJECT_ROOT / "data/evaluation/ca_rewind_e70_stepwise_principle_swebench300_20260628_full300_20260628_062955/results.jsonl",
        tasks,
        out_dir,
    )
    export_rewind_run(
        "e70_control",
        PROJECT_ROOT / "data/evaluation/ca_rewind_e70_no_stepwise_control_swebench300_20260628_full300_20260629_000716/results.jsonl",
        tasks,
        out_dir,
    )


if __name__ == "__main__":
    main()
