#!/usr/bin/env python3
"""Prepare, merge, and audit the Yingboyun Qwen3.5-9B Lite continuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


CODE = Path("/root/MICA/code_ready")
ROOT = Path("/root/data/mica_experiments/qwen35_9b_swe_lite_full300")
IMPORTED = ROOT / "imported_from_gaoling138_20260911/artifacts"
IMPORTED_BASE = IMPORTED / "qwen35_9b_full_baseline_20260801"
IMPORTED_CLOSURE = IMPORTED / "qwen35_9b_lite_baseline_closure_20260909"
IMPORTED_FROZEN = (
    IMPORTED
    / "mica_frozen_act_qwen35_20260909/qwen35_9b/swe_lite"
)
IMPORTED_METHODS = (
    IMPORTED
    / "mica_methods_test150_20260909/qwen35_9b"
)
ACTIVE_COMPARISON = Path(
    "/root/data/mica_experiments/yingboyun_lite_comparison_methods/qwen35_9b"
)
RUN_ID = "qwen35-9b-swe-lite-baseline-completion-20260912"
RUN_ROOT = ROOT / "current/baseline" / RUN_ID
RERUN_SELECT = ROOT / "preparation/select/baseline_rerun7.txt"
RERUN_MODEL = "qwen35-9b-act-baseline-rerun7"
RERUN_PREDICTIONS = ROOT / "current/official_eval/predictions"
RERUN_EVALUATION = ROOT / "current/official_eval/evaluation"
CANONICAL = ROOT / "current/final_baseline"
FULL300 = CODE / "data/splits/fullset_method_protocol_20260810/swe_lite_full300.txt"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def ids_from(path: Path) -> list[str]:
    if path.suffix == ".json":
        values = json.loads(path.read_text())
        ids = [str(value) for value in values]
    else:
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"non-unique or empty ID set: {path}")
    return ids


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rewrite_paths(value: object, old_prefix: str, new_prefix: str) -> object:
    if isinstance(value, str):
        return value.replace(old_prefix, new_prefix)
    if isinstance(value, list):
        return [rewrite_paths(item, old_prefix, new_prefix) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_paths(item, old_prefix, new_prefix) for key, item in value.items()}
    return value


def init_comparison() -> None:
    manifest = json.loads((IMPORTED_FROZEN / "frozen_manifest.json").read_text())
    unresolved = ids_from(IMPORTED_FROZEN / "unresolved.json")
    if len(unresolved) != 90:
        raise ValueError(f"expected 90 frozen unresolved test cases, got {len(unresolved)}")
    if sha256(IMPORTED_FROZEN / "unresolved.json") == "":
        raise AssertionError("unreachable")
    if manifest.get("unresolved_ids_sha256") != hashlib.sha256(
        ("\n".join(unresolved) + "\n").encode()
    ).hexdigest():
        # The imported JSON has a different byte representation; the manifest
        # hashes the canonical newline-delimited IDs.
        raise ValueError("frozen unresolved ID digest mismatch")

    frozen = ACTIVE_COMPARISON / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    atomic_json(frozen / "test_unresolved.json", unresolved)
    atomic_text(frozen / "test_unresolved.txt", "\n".join(unresolved) + "\n")
    shutil.copy2(IMPORTED_FROZEN / "frozen_manifest.json", frozen / "imported_frozen_manifest.json")
    trajectory_link = frozen / "trajectories"
    if not trajectory_link.exists() and not trajectory_link.is_symlink():
        trajectory_link.symlink_to(IMPORTED_FROZEN / "trajectories", target_is_directory=True)

    source_names = {"agenttracer_v2": "agentracer", "llm_as_judge": "llm_judge"}
    imported_counts: dict[str, int] = {}
    for active_name, source_name in source_names.items():
        source = IMPORTED_METHODS / source_name / "swe_lite/recovery"
        destination = ACTIVE_COMPARISON / "arms" / active_name
        generation = destination / "generation"
        generation.mkdir(parents=True, exist_ok=True)
        rewind = destination / "rewind"
        if not rewind.exists():
            shutil.copytree(source / "rewind", rewind)
        result_target = generation / "results.jsonl"
        if not result_target.exists():
            old_prefix = str(
                Path("/new_disk1/jiayue_pu_data/mica_methods_test150_20260909")
                / "qwen35_9b" / source_name / "swe_lite/recovery/rewind"
            )
            rows = [
                rewrite_paths(row, old_prefix, str(rewind))
                for row in read_jsonl(source / "generation/results.jsonl")
            ]
            atomic_text(
                result_target,
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            )
        imported_counts[active_name] = len(read_jsonl(result_target))

    atomic_json(
        ACTIVE_COMPARISON / "IMPORT_PROVENANCE.json",
        {
            "schema_version": 1,
            "created_at": now(),
            "source_server": "gaoling_138_vpn",
            "source_frozen_bundle": str(IMPORTED_FROZEN),
            "source_methods": str(IMPORTED_METHODS),
            "frozen_test_unresolved": len(unresolved),
            "frozen_ids_sha256": manifest["unresolved_ids_sha256"],
            "imported_result_rows": imported_counts,
            "continuation_policy": (
                "Keep valid semantic outcomes; retry infrastructure, locator, and stale "
                "validation outcomes under BuildKit v2 with the same Qwen3.5-9B model."
            ),
        },
    )
    print(json.dumps({"initialized": True, "imported_rows": imported_counts}))


def export_rerun_predictions() -> None:
    ids = ids_from(RERUN_SELECT)
    predictions: list[dict] = []
    provenance: list[dict] = []
    missing: list[str] = []
    for instance_id in ids:
        done = RUN_ROOT / "state/done" / instance_id
        fields: dict[str, str] = {}
        if done.is_file():
            for line in done.read_text().splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    fields[key] = value
        output = Path(fields.get("output", ""))
        candidates: list[tuple[float, dict, Path]] = []
        if output.is_dir():
            for path in output.rglob("output*.jsonl"):
                for row in read_jsonl(path):
                    if row.get("instance_id") != instance_id or row.get("error") is not None:
                        continue
                    patch = str((row.get("test_result") or {}).get("git_patch") or "")
                    candidates.append((path.stat().st_mtime, row, path))
        if not candidates:
            missing.append(instance_id)
            continue
        _, row, source = max(candidates, key=lambda item: item[0])
        patch = str((row.get("test_result") or {}).get("git_patch") or "")
        predictions.append(
            {
                "instance_id": instance_id,
                "model_patch": patch,
                "model_name_or_path": RERUN_MODEL,
            }
        )
        provenance.append(
            {
                "instance_id": instance_id,
                "source": str(source),
                "source_sha256": sha256(source),
                "patch_chars": len(patch),
            }
        )
    if missing:
        raise SystemExit(f"missing successful generation rows: {missing}")
    model_root = RERUN_PREDICTIONS / RERUN_MODEL
    atomic_text(
        model_root / "predictions.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
    )
    atomic_text(
        model_root / "provenance.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in provenance),
    )
    atomic_json(
        RERUN_PREDICTIONS / "manifest.json",
        {
            "schema_version": 1,
            "created_at": now(),
            "model": RERUN_MODEL,
            "instances": len(ids),
            "ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "nonempty_patches": sum(bool(row["model_patch"].strip()) for row in predictions),
        },
    )
    print(json.dumps({"exported": len(predictions), "model": RERUN_MODEL}))


def status_id(path: Path) -> str:
    value = json.loads(path.read_text())
    return str(value.get("instance_id") or path.parent.name.replace("--", "__"))


def consolidate_baseline() -> None:
    ids = ids_from(FULL300)
    rerun_ids = set(ids_from(RERUN_SELECT))
    sources: dict[str, tuple[dict, Path, str]] = {}

    for path in (IMPORTED_BASE / "eval/lite_official").glob("*/status.json"):
        value = json.loads(path.read_text())
        if value.get("status") in {"resolved", "unresolved"}:
            sources[status_id(path)] = (value, path, "imported_main")
    for path in (IMPORTED_CLOSURE / "eval").glob("*/status.json"):
        value = json.loads(path.read_text())
        if value.get("status") in {"resolved", "unresolved"}:
            sources[status_id(path)] = (value, path, "imported_closure")
    rerun_root = RERUN_EVALUATION / "models" / RERUN_MODEL / "status"
    for instance_id in rerun_ids:
        path = rerun_root / f"{instance_id}.json"
        if not path.is_file():
            raise ValueError(f"missing rerun official status: {instance_id}")
        value = json.loads(path.read_text())
        if value.get("status") not in {"resolved", "unresolved"}:
            raise ValueError(f"non-binary rerun official status: {instance_id}: {value.get('status')}")
        sources[instance_id] = (value, path, "yingboyun_rerun7")

    missing = [instance_id for instance_id in ids if instance_id not in sources]
    if missing:
        raise ValueError(f"canonical baseline still misses {len(missing)} cases: {missing}")
    status_root = CANONICAL / "status"
    counts: Counter[str] = Counter()
    provenance: list[dict] = []
    for instance_id in ids:
        value, source, phase = sources[instance_id]
        state = str(value["status"])
        counts[state] += 1
        atomic_json(
            status_root / f"{instance_id}.json",
            {
                **value,
                "instance_id": instance_id,
                "status": state,
                "canonicalized_at": now(),
                "canonical_source_phase": phase,
                "canonical_source": str(source),
            },
        )
        provenance.append(
            {
                "instance_id": instance_id,
                "status": state,
                "source_phase": phase,
                "source": str(source),
                "source_sha256": sha256(source),
            }
        )
    summary = {
        "schema_version": 1,
        "updated_at": now(),
        "dataset": "SWE-bench_Lite",
        "model": "Qwen3.5-9B",
        "method": "act_only_baseline",
        "instances": 300,
        "resolved": counts["resolved"],
        "unresolved": counts["unresolved"],
        "resolved_ratio": counts["resolved"] / 300,
        "all_binary": counts["resolved"] + counts["unresolved"] == 300,
        "imported_binary_before_continuation": 293,
        "yingboyun_rerun_cases": len(rerun_ids),
    }
    if not summary["all_binary"]:
        raise AssertionError(summary)
    atomic_json(CANONICAL / "summary.json", summary)
    atomic_text(
        CANONICAL / "provenance.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in provenance),
    )
    (CANONICAL / "BASELINE_OFFICIAL_COMPLETE").touch()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def valid_method_rows(path: Path, ids: set[str]) -> dict[str, dict]:
    latest = {str(row.get("task_id") or ""): row for row in read_jsonl(path)}
    valid: dict[str, dict] = {}
    for task_id, row in latest.items():
        if task_id not in ids or row.get("ca_analysis_failed"):
            continue
        reasons = [str(row.get("final_failure_reason") or "").lower()]
        reasons.extend(
            str(item.get("reflection_reason") or "").lower()
            for item in row.get("rounds") or []
            if isinstance(item, dict)
        )
        if "infrastructure" in reasons:
            continue
        if row.get("validation_protocol") not in {
            "official_instance_image_v1",
            "official_testspec_buildkit_v2",
        }:
            continue
        valid[task_id] = row
    return valid


def export_methods() -> None:
    task_file = ACTIVE_COMPARISON / "frozen/test_unresolved.json"
    ids = ids_from(task_file)
    id_set = set(ids)
    output = ACTIVE_COMPARISON / "official_eval/predictions"
    exporter = CODE / "scripts/export_latest_rewind_predictions.py"
    models = {
        "agenttracer_v2": "qwen35-9b-agenttracer-v2-test90",
        "llm_as_judge": "qwen35-9b-llm-as-judge-test90",
    }
    for method, model in models.items():
        results = ACTIVE_COMPARISON / "arms" / method / "generation/results.jsonl"
        valid = valid_method_rows(results, id_set)
        if set(valid) != id_set:
            raise ValueError(f"{method} has only {len(valid)}/90 valid semantic outcomes")
        model_root = output / model
        subprocess.run(
            [
                str(CODE / ".venv/bin/python"),
                str(exporter),
                "--results",
                str(results),
                "--task-ids",
                str(task_file),
                "--output",
                str(model_root / "predictions.jsonl"),
                "--manifest",
                str(model_root / "provenance.jsonl"),
                "--model-name",
                model,
            ],
            check=True,
        )
    atomic_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "created_at": now(),
            "dataset": "SWE-bench_Lite",
            "subset": "frozen test150 baseline-official-unresolved",
            "instances_per_method": 90,
            "models": list(models.values()),
        },
    )
    print(json.dumps({"exported_methods": models, "instances": 90}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("init-comparison", "export-rerun", "consolidate-baseline", "export-methods"),
    )
    args = parser.parse_args()
    {
        "init-comparison": init_comparison,
        "export-rerun": export_rerun_predictions,
        "consolidate-baseline": consolidate_baseline,
        "export-methods": export_methods,
    }[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
