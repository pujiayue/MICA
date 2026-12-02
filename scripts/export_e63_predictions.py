"""Export E63 CA-rewind predictions for SWE-bench official evaluation.

The E63 results.jsonl files contain success flags but not patches.  This script
recovers patches from:

1. Successful rewind replay trajectories under
   experiments/final_3layer/data/trajectories/rewind/{tag}_{timestamp}/...
2. Act-only successful trajectories under data/trajectories/test, selected by
   task id and the run time window.

Failed tasks are emitted with an empty patch so official evaluation can keep the
full 300-task denominator.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RunSpec:
    name: str
    results: Path
    rewind_roots: tuple[Path, ...]
    act_start: datetime
    act_end: datetime


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(errors="ignore").splitlines() if line.strip()]


def _finish_record(path: Path) -> dict | None:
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


def _task_id_from_replay(path: Path) -> str | None:
    # replay_astropy__astropy-12907_b572fa04.jsonl -> astropy__astropy-12907
    name = path.name
    if not name.startswith("replay_") or not name.endswith(".jsonl"):
        return None
    stem = name[len("replay_") : -len(".jsonl")]
    if "_" not in stem:
        return None
    return stem.rsplit("_", 1)[0]


def _parent_act_patch(path: Path, task_id: str) -> tuple[str, str] | None:
    """Return the parent act trajectory patch for a replay path, if available."""
    # .../rewind/<tag>/<traj8>/roundN/replay_<task>_<id>.jsonl
    if len(path.parts) < 4:
        return None
    traj8 = path.parent.parent.name
    candidates = sorted((PROJECT_ROOT / "data" / "trajectories" / "test").glob(f"{task_id}_{traj8}.jsonl"))
    for candidate in candidates:
        finish = _finish_record(candidate)
        patch = (finish or {}).get("final_patch") or ""
        if patch.strip():
            return patch, str(candidate)
    return None


def collect_successful_rewind_patches(roots: Iterable[Path]) -> dict[str, tuple[str, str, str]]:
    patches: dict[str, tuple[str, str]] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.jsonl")):
            task_id = _task_id_from_replay(path)
            if not task_id:
                continue
            finish = _finish_record(path)
            if not finish or not finish.get("success"):
                continue
            patch = finish.get("final_patch") or ""
            source = "rewind"
            source_path = str(path)
            if not patch.strip():
                parent = _parent_act_patch(path, task_id)
                if not parent:
                    continue
                patch, source_path = parent
                source = "rewind_parent_act"
            # Later successful rounds should replace earlier ones.
            patches[task_id] = (patch, source_path, source)
    return patches


def _parse_dt(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def find_act_patch(task_id: str, start: datetime, end: datetime) -> tuple[str, str] | None:
    candidates: list[tuple[datetime, Path, dict]] = []
    for path in (PROJECT_ROOT / "data" / "trajectories" / "test").glob(f"{task_id}_*.jsonl"):
        rows = _read_jsonl(path)
        if not rows:
            continue
        meta = rows[0]
        if meta.get("record_type") != "meta" or meta.get("task_id") != task_id:
            continue
        started = _parse_dt(meta.get("started_at", ""))
        if started is None or not (start <= started <= end):
            continue
        finish = None
        for rec in reversed(rows):
            if rec.get("record_type") == "finish":
                finish = rec
                break
        if not finish or not finish.get("success"):
            continue
        patch = finish.get("final_patch") or ""
        if not patch.strip():
            continue
        candidates.append((started, path, finish))
    if not candidates:
        return None
    # Use the latest successful act trajectory inside the run window.
    candidates.sort(key=lambda item: item[0])
    _, path, finish = candidates[-1]
    return finish.get("final_patch") or "", str(path)


def find_latest_successful_act_patch(task_id: str) -> tuple[str, str] | None:
    """Fallback for act-only successes when the recorded run window is too narrow."""
    candidates: list[tuple[datetime, Path, dict]] = []
    for path in (PROJECT_ROOT / "data" / "trajectories" / "test").glob(f"{task_id}_*.jsonl"):
        rows = _read_jsonl(path)
        if not rows:
            continue
        meta = rows[0]
        if meta.get("record_type") != "meta" or meta.get("task_id") != task_id:
            continue
        finish = None
        for rec in reversed(rows):
            if rec.get("record_type") == "finish":
                finish = rec
                break
        if not finish or not finish.get("success"):
            continue
        patch = finish.get("final_patch") or ""
        if not patch.strip():
            continue
        started = _parse_dt(meta.get("started_at", "")) or datetime.min
        candidates.append((started, path, finish))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, path, finish = candidates[-1]
    return finish.get("final_patch") or "", str(path)


def export_run(spec: RunSpec, output_dir: Path) -> None:
    rows = _read_jsonl(spec.results)
    rewind_patches = collect_successful_rewind_patches(spec.rewind_roots)

    predictions = []
    manifest = []
    missing = []

    for row in rows:
        task_id = row["task_id"]
        patch = ""
        source = "empty_failed"
        source_path = ""
        if row.get("rewind_success"):
            found = rewind_patches.get(task_id)
            if found:
                patch, source_path, source = found
            else:
                missing.append({"task_id": task_id, "reason": "missing_rewind_patch"})
        elif row.get("act_success"):
            found = find_act_patch(task_id, spec.act_start, spec.act_end)
            if not found:
                found = find_latest_successful_act_patch(task_id)
                if found:
                    source = "act_outside_window"
            if found:
                patch, source_path = found
                if source != "act_outside_window":
                    source = "act"
            else:
                missing.append({"task_id": task_id, "reason": "missing_act_patch"})

        predictions.append({
            "instance_id": task_id,
            "model_patch": patch,
            "model_name_or_path": f"mica-e63-{spec.name}",
        })
        manifest.append({
            "instance_id": task_id,
            "source": source,
            "source_path": source_path,
            "local_act_success": bool(row.get("act_success")),
            "local_rewind_success": bool(row.get("rewind_success")),
            "local_final_success": bool(row.get("final_success")),
            "patch_chars": len(patch),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{spec.name}_predictions.jsonl"
    manifest_path = output_dir / f"{spec.name}_manifest.jsonl"
    missing_path = output_dir / f"{spec.name}_missing.jsonl"
    pred_path.write_text("\n".join(json.dumps(x) for x in predictions) + "\n")
    manifest_path.write_text("\n".join(json.dumps(x) for x in manifest) + "\n")
    missing_path.write_text("\n".join(json.dumps(x) for x in missing) + ("\n" if missing else ""))

    n_patch = sum(1 for x in manifest if x["patch_chars"] > 0)
    n_final = sum(1 for x in rows if x.get("final_success"))
    print(f"{spec.name}: wrote {pred_path}")
    print(f"  rows={len(rows)} local_final_success={n_final} patches={n_patch} missing={len(missing)}")
    if missing:
        print(f"  missing details: {missing_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="data/evaluation/e64_official_harness_full_20260624/predictions",
    )
    args = parser.parse_args()
    out = PROJECT_ROOT / args.output_dir

    specs = [
        RunSpec(
            name="qwen",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_qwen_swebench300_20260616_153554/results.jsonl",
            rewind_roots=(PROJECT_ROOT / "experiments/final_3layer/data/trajectories/rewind/qwen_20260616_153554",),
            act_start=datetime(2026, 6, 16, 23, 30),
            act_end=datetime(2026, 6, 19, 7, 45),
        ),
        RunSpec(
            name="deepseek",
            results=PROJECT_ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_deepseek_swebench300_20260617_020556/results.jsonl",
            rewind_roots=(
                PROJECT_ROOT / "experiments/final_3layer/data/trajectories/rewind/deepseek_20260617_020556",
                PROJECT_ROOT / "experiments/final_3layer/data/trajectories/rewind/deepseek_20260618_153558",
            ),
            act_start=datetime(2026, 6, 17, 10, 0),
            act_end=datetime(2026, 6, 19, 12, 30),
        ),
    ]

    # DeepSeek was split into 235 + 65 result files; merge rows before export.
    deepseek_main = specs[1].results
    deepseek_resume = PROJECT_ROOT / "experiments/final_3layer/data/evaluation/ca_rewind_deepseek_swebench300_20260618_153558/results.jsonl"
    merged_dir = out / "_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = merged_dir / "deepseek_results_merged.jsonl"
    merged.write_text(deepseek_main.read_text() + deepseek_resume.read_text())
    specs[1] = RunSpec(
        name="deepseek",
        results=merged,
        rewind_roots=specs[1].rewind_roots,
        act_start=specs[1].act_start,
        act_end=specs[1].act_end,
    )

    for spec in specs:
        export_run(spec, out)


if __name__ == "__main__":
    main()
