#!/usr/bin/env python3
"""Freeze currently valid Qwen3.5-9B L1 patches for paired official eval.

Generation may continue after this snapshot.  Only rows with a real non-empty
rewind-trajectory patch and no retryable infrastructure/empty-patch failure are
included.  Pure-method official outcomes are pinned for casewise comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


CODE = Path(__file__).resolve().parents[1]
V3 = Path(
    "/root/data/mica_experiments/yingboyun_qwen35_9b_l1_pure_locator_v3_20260923"
)
PURE = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b"
    "/official_eval/evaluation/models"
)
PURE_MODEL = {
    "agentracer": "qwen35-9b-agenttracer-v2-test90",
    "llmjudge": "qwen35-9b-llm-as-judge-test90",
}


def latest_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("task_id"):
            rows[str(row["task_id"])] = row
    return rows


def final_patch(path: Path) -> str:
    if not path.is_file():
        return ""
    patch = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("record_type") == "finish":
            patch = str(row.get("final_patch") or "")
    return patch


def valid_patch(row: dict) -> tuple[str, str]:
    if row.get("ca_analysis_failed") or str(row.get("final_failure_reason") or "").lower() in {
        "infrastructure", "empty_patch_retry_required"
    }:
        return "", ""
    for round_row in reversed(row.get("rounds") or []):
        source = str(round_row.get("new_trajectory_path") or "")
        if not source or source == "(dry-run)":
            continue
        patch = final_patch(Path(source))
        if patch.strip():
            return patch, source
    return "", ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument(
        "--v4-root", type=Path,
        help="Snapshot only valid v4 results from v3-official-unresolved cases.",
    )
    parser.add_argument(
        "--v5-root", type=Path,
        help="Snapshot only valid v5 results from both-officially-failed cases.",
    )
    parser.add_argument(
        "--v5-gate-root", type=Path,
        help="Snapshot valid v5 pure-method-success retention-gate results.",
    )
    parser.add_argument(
        "--v3-eval-root", type=Path,
        help="Required with --v4-root to verify each v4 case failed v3 official eval.",
    )
    parser.add_argument(
        "--exclude-snapshot-root", type=Path,
        help="Do not re-evaluate cases already pinned in this earlier snapshot.",
    )
    args = parser.parse_args()
    if sum(bool(x) for x in (args.v4_root, args.v5_root, args.v5_gate_root)) > 1:
        parser.error("v4/v5/v5-gate source roots are mutually exclusive")
    if bool(args.v4_root) != bool(args.v3_eval_root):
        parser.error("--v4-root and --v3-eval-root must be given together")
    root = args.snapshot_root
    if root.exists():
        parser.error(f"snapshot already exists; refusing to overwrite: {root}")
    root.mkdir(parents=True)
    overview: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.v5_gate_root or args.v5_root or args.v4_root or V3),
        "arms": {},
    }
    for backend, pure_model in PURE_MODEL.items():
        arm = root / backend
        arm.mkdir()
        results = (
            (args.v5_gate_root or args.v5_root or args.v4_root) / backend / "generation/results.jsonl"
            if args.v5_gate_root or args.v5_root or args.v4_root
            else V3 / f"new_l1_{backend}/generation/results.jsonl"
        )
        source_sha = hashlib.sha256(results.read_bytes()).hexdigest()
        v3_failed = None
        if args.v4_root:
            v3_failed = set(json.loads(
                (args.v4_root / backend / "selected_failed.json").read_text()
            ))
        v5_eligible = None
        if args.v5_root:
            v5_eligible = set(json.loads(
                (args.v5_root / backend / "selected_both_failed.json").read_text()
            ))
            ledger = {
                item["instance_id"]: item
                for line in (args.v5_root / backend / "oracle_best_case_ledger.jsonl").read_text().splitlines()
                if line.strip()
                for item in (json.loads(line),)
            }
        gate_eligible = None
        if args.v5_gate_root:
            gate_eligible = set(json.loads(
                (args.v5_gate_root / backend / "pure_success_gate_ids.json").read_text()
            ))
        selected: list[str] = []
        pinned: list[dict] = []
        excluded: set[str] = set()
        if args.exclude_snapshot_root:
            excluded = {
                json.loads(line)["instance_id"]
                for line in (
                    args.exclude_snapshot_root / backend / "pinned_cases.jsonl"
                ).read_text().splitlines()
                if line.strip()
            }
        for task_id, row in sorted(latest_rows(results).items()):
            if task_id in excluded:
                continue
            patch, trajectory = valid_patch(row)
            if not patch:
                continue
            if v3_failed is not None:
                if task_id not in v3_failed:
                    raise AssertionError(f"v4 generated non-v3-failed case: {task_id}")
                v3_model_roots = list(
                    (args.v3_eval_root / backend / "evaluation/models").iterdir()
                )
                if len(v3_model_roots) != 1:
                    raise RuntimeError(f"expected one v3 model for {backend}")
                v3_status = json.loads(
                    (v3_model_roots[0] / "status" / f"{task_id}.json").read_text()
                )["status"]
                if v3_status != "unresolved":
                    raise AssertionError(f"v4 case is not v3 officially failed: {task_id}")
            if v5_eligible is not None:
                if task_id not in v5_eligible:
                    raise AssertionError(f"v5 generated non-both-failed case: {task_id}")
                source = ledger[task_id]
                if source["v3_official"] != "unresolved" or source["v4_official"] != "unresolved":
                    raise AssertionError(f"v5 input labels are not both failed: {task_id}")
            if gate_eligible is not None and task_id not in gate_eligible:
                raise AssertionError(f"v5 gate contains non-pure-success case: {task_id}")
            status_path = PURE / pure_model / "status" / f"{task_id}.json"
            pure_status = json.loads(status_path.read_text())["status"]
            if pure_status not in {"resolved", "unresolved"}:
                raise RuntimeError(f"pure official result is not binary: {status_path}")
            if gate_eligible is not None and pure_status != "resolved":
                raise AssertionError(f"v5 gate case not pure-method resolved: {task_id}")
            selected.append(task_id)
            pinned.append({
                "instance_id": task_id,
                "pure_status": pure_status,
                **({"v3_status": "unresolved"} if args.v4_root else {}),
                **({"v3_status": "unresolved", "v4_status": "unresolved"}
                   if args.v5_root else {}),
                "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                "patch_chars": len(patch),
                "trajectory": trajectory,
                "generation_final_success": bool(row.get("final_success")),
            })
        if not selected:
            raise RuntimeError(f"no valid generated patches for {backend}")
        # Check retention first, then newly recovered cases.  This changes
        # evaluation order only; the selected set and frozen patches are fixed.
        pinned.sort(key=lambda row: (row["pure_status"] != "resolved", row["instance_id"]))
        selected = [row["instance_id"] for row in pinned]
        task_file = arm / "task_ids.json"
        task_file.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
        (arm / "pinned_cases.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pinned)
        )
        model = (
            f"qwen35-9b-l1-{backend}-v5-pure-success-gate"
            if args.v5_gate_root else (
            f"qwen35-9b-l1-{backend}-v5-both-failed-partial"
            if args.v5_root else (
                f"qwen35-9b-l1-{backend}-v4-failed-only-partial"
                if args.v4_root else f"qwen35-9b-l1-{backend}-verbatim-v3-partial"
            ))
        )
        predictions = arm / "predictions" / model / "predictions.jsonl"
        export = subprocess.run(
            [
                "/usr/bin/python3", "-S",
                str(CODE / "scripts/export_latest_rewind_predictions.py"),
                "--results", str(results), "--task-ids", str(task_file),
                "--output", str(predictions),
                "--manifest", str(predictions.parent / "provenance.jsonl"),
                "--model-name", model, "--require-nonempty-patches",
            ],
            capture_output=True, text=True, check=False,
        )
        if export.returncode:
            raise RuntimeError(f"prediction export failed for {backend}: {export.stdout} {export.stderr}")
        actual = {
            row["instance_id"]: hashlib.sha256(row["model_patch"].encode()).hexdigest()
            for row in (json.loads(line) for line in predictions.read_text().splitlines())
        }
        if actual != {row["instance_id"]: row["patch_sha256"] for row in pinned}:
            raise AssertionError(f"exported patches differ from pinned snapshot: {backend}")
        overview["arms"][backend] = {
            "valid_generated": len(selected),
            "pure_resolved_on_selected": sum(row["pure_status"] == "resolved" for row in pinned),
            "pure_unresolved_on_selected": sum(row["pure_status"] == "unresolved" for row in pinned),
            "results_sha256_at_snapshot": source_sha,
            "model": model,
            "select": str(task_file),
            "predictions_root": str(arm / "predictions"),
            "eval_root": str(arm / "evaluation"),
        }
    (root / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
