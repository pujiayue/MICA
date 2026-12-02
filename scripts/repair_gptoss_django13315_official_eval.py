#!/usr/bin/env python3
"""Replace the infrastructure-corrupted GPTOSS patch and close its official eval."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


INSTANCE = "django__django-13315"
MODEL = "gptoss20b-act-baseline-final"
REPO = Path("/root/MICA/code_ready")
OFFICIAL = Path("/root/data/mica_experiments/yingboyun_lite_official_eval")
RERUN = Path(
    "/root/data/mica_experiments/gptoss20b_swe_lite_evalerror_rerun/baseline/"
    "gptoss20b-swe-lite-evalerror-django13315-rerun-seed20260727/cases/"
    "django__django-13315/attempt-1"
)
REPAIR = OFFICIAL / "repair" / "gptoss_django13315_rerun_20260831"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def source_row() -> tuple[dict, Path]:
    matches: list[tuple[dict, Path]] = []
    for path in sorted(RERUN.glob("generation/**/output*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == INSTANCE and row.get("error") is None:
                matches.append((row, path))
    if not matches:
        raise ValueError("new rerun has no successful generation row")
    plain = [value for value in matches if value[1].name == "output.jsonl"]
    return (plain or matches)[-1]


def sanitized_patch(row: dict) -> tuple[str, dict]:
    patch = str((row.get("test_result") or {}).get("git_patch") or row.get("model_patch") or "")
    blocks = [
        value for value in re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)
        if value.startswith("diff --git ")
    ]
    retained: list[str] = []
    mode_only = 0
    for block in blocks:
        if "\n@@ " not in block and "\nold mode " in block and "\nnew mode " in block:
            mode_only += 1
            continue
        # A real content hunk may share its diff header with the same
        # extraction-induced chmod metadata. Keep the hunk but remove those
        # two metadata lines.
        block = re.sub(r"^old mode 100644\nnew mode 100755\n", "", block, flags=re.MULTILINE)
        retained.append(block)
    clean = "".join(retained)
    if not clean.strip() or "diff --git a/django/forms/models.py" not in clean:
        raise ValueError("sanitization did not retain the intended source change")
    if any(token in clean for token in ("old mode 100644", "new mode 100755")):
        raise ValueError("mode-only transport noise remains in sanitized patch")
    return clean, {
        "raw_patch_chars": len(patch),
        "raw_diff_blocks": len(blocks),
        "removed_mode_only_blocks": mode_only,
        "sanitized_patch_chars": len(clean),
        "retained_diff_blocks": len(retained),
    }


def replace_jsonl(path: Path, instance_id: str, replacement: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    found = 0
    with path.open(errors="replace") as source, temporary.open("w") as output:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == instance_id:
                row = replacement
                found += 1
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    if found != 1:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"expected one {instance_id} row in {path}, found {found}")
    temporary.replace(path)


def image_manifest_row() -> dict[str, str]:
    path = REPO / "data/swebench_lite_image_manifest.tsv"
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t"), strict=True))
        if row["instance_id"] == INSTANCE:
            return row
    raise ValueError("image manifest row missing")


def main() -> int:
    REPAIR.mkdir(parents=True, exist_ok=True)
    row, row_path = source_row()
    patch, audit = sanitized_patch(row)
    prediction = {
        "instance_id": INSTANCE,
        "model_patch": patch,
        "model_name_or_path": MODEL,
    }
    prediction_path = REPAIR / "prediction.jsonl"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False) + "\n")
    audit.update(
        {
            "source_row": str(row_path),
            "source_row_sha256": sha256(row_path),
            "prediction_sha256": hashlib.sha256(
                json.dumps(prediction, sort_keys=True).encode()
            ).hexdigest(),
            "normalization": "remove pure chmod-only diff blocks introduced by OCI extraction",
        }
    )
    atomic_json(REPAIR / "patch_normalization.json", audit)

    image_row = image_manifest_row()
    image_root = Path("/root/data/swebench_lite_official_images")
    archive = image_root / image_row["tar_name"]
    valid_marker = archive.with_name(archive.name + ".docker_archive_valid")
    if not valid_marker.is_file():
        archive = image_root / ".recovered" / archive.name
    if not archive.is_file():
        raise FileNotFoundError(archive)
    remote_image = image_row["remote_image"]
    local_image = image_row["local_image"]
    docker_host = os.environ.get("DOCKER_HOST", "")
    if not docker_host:
        raise ValueError("DOCKER_HOST is required")
    env = os.environ.copy()
    env["DOCKER_API_VERSION"] = "1.45"
    lock = Path("/root/data/mica_experiments/swebench_lite_prebuild/docker-operation.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        inspected = subprocess.run(
            ["docker", "image", "inspect", remote_image], env=env,
            capture_output=True, timeout=30,
        )
        if inspected.returncode != 0:
            with (REPAIR / "image-load.log").open("a") as output:
                loaded = subprocess.run(
                    ["docker", "load", "-i", str(archive)], env=env,
                    stdout=output, stderr=subprocess.STDOUT, timeout=3600,
                )
            if loaded.returncode != 0:
                raise RuntimeError(f"official image load failed rc={loaded.returncode}")
        if subprocess.run(
            ["docker", "image", "inspect", remote_image], env=env,
            capture_output=True, timeout=30,
        ).returncode != 0:
            subprocess.run(
                ["docker", "tag", local_image, remote_image], env=env,
                check=True, capture_output=True, timeout=60,
            )

    run_id = "gptoss20b-django13315-evalerror-rerun-20260831"
    case_root = REPAIR / "official_eval"
    command = [
        str(REPO / "integrations/openhands-benchmarks/.venv/bin/python"),
        str(REPO / "scripts/run_yingboyun_lite_buildkit_case.py"),
        "--dataset-json", str(REPO / "integrations/openhands-benchmarks/swebench_lite_tasks_local.json"),
        "--prediction", str(prediction_path),
        "--case-root", str(case_root),
        "--instance-id", INSTANCE,
        "--instance-image", remote_image,
        "--run-id", run_id,
        "--docker-host", docker_host,
        "--timeout", "1800",
    ]
    with (REPAIR / "official-eval.log").open("a") as output:
        completed = subprocess.run(
            command, cwd=REPO, env=env, stdout=output,
            stderr=subprocess.STDOUT, timeout=3000,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"official BuildKit eval failed rc={completed.returncode}")
    report_path = (
        case_root / "logs/run_evaluation" / run_id / MODEL / INSTANCE / "report.json"
    )
    report = json.loads(report_path.read_text())
    resolved = bool((report.get(INSTANCE) or {}).get("resolved"))

    model_root = OFFICIAL / "predictions" / MODEL
    status_path = OFFICIAL / "evaluation/models" / MODEL / "status" / f"{INSTANCE}.json"
    previous = REPAIR / "previous"
    previous.mkdir(parents=True, exist_ok=True)
    for path in (
        status_path,
        model_root / "predictions.jsonl",
        model_root / "provenance.jsonl",
        model_root / "manifest.json",
        OFFICIAL / "predictions/manifest.json",
        OFFICIAL / "evaluation/summary.json",
    ):
        target = previous / path.name
        if path.is_file() and not target.exists():
            shutil.copy2(path, target)

    replace_jsonl(model_root / "predictions.jsonl", INSTANCE, prediction)
    provenance = {
        "instance_id": INSTANCE,
        "source_kind": "evalerror_generation_rerun",
        "source": str(RERUN),
        "source_row": str(row_path),
        "source_row_sha256": sha256(row_path),
        "normalization_audit": str(REPAIR / "patch_normalization.json"),
        "empty_patch": False,
    }
    replace_jsonl(model_root / "provenance.jsonl", INSTANCE, provenance)
    atomic_json(
        status_path,
        {
            "instance_id": INSTANCE,
            "status": "resolved" if resolved else "unresolved",
            "resolved": resolved,
            "official_harness_completed": False,
            "official_test_spec_and_grading_completed": True,
            "execution_transport": "buildkit",
            "official_report": str(report_path),
            "model_name_or_path": MODEL,
            "prediction_sha256": audit["prediction_sha256"],
            "run_id": run_id,
            "repair_of_prior_eval_error": True,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )

    model_manifest_path = model_root / "manifest.json"
    model_manifest = json.loads(model_manifest_path.read_text())
    model_manifest["rerun_predictions_used"] = int(model_manifest.get("rerun_predictions_used", 0)) + 1
    model_manifest["evalerror_repairs_used"] = 1
    model_manifest["predictions_sha256"] = sha256(model_root / "predictions.jsonl")
    model_manifest["provenance_sha256"] = sha256(model_root / "provenance.jsonl")
    atomic_json(model_manifest_path, model_manifest)
    global_manifest_path = OFFICIAL / "predictions/manifest.json"
    global_manifest = json.loads(global_manifest_path.read_text())
    global_manifest["models"] = [
        model_manifest if value.get("model_name_or_path") == MODEL else value
        for value in global_manifest["models"]
    ]
    atomic_json(global_manifest_path, global_manifest)

    eval_root = OFFICIAL / "evaluation"
    models: dict[str, dict[str, int]] = {}
    all_binary = True
    for model_dir in sorted((eval_root / "models").iterdir()):
        if not model_dir.is_dir():
            continue
        counts = {"resolved": 0, "unresolved": 0, "eval_error": 0, "pending": 0}
        for instance_id in [line.strip() for line in Path(
            "/root/data/mica_experiments/gptoss20b_swe_lite_full300/preparation/select/swe_lite_full300.txt"
        ).read_text().splitlines() if line.strip()]:
            path = model_dir / "status" / f"{instance_id}.json"
            state = str(json.loads(path.read_text()).get("status")) if path.is_file() else "pending"
            counts[state if state in counts else "pending"] += 1
        counts["terminal"] = 300 - counts["pending"]
        models[model_dir.name] = counts
        all_binary = all_binary and counts["resolved"] + counts["unresolved"] == 300
    atomic_json(
        eval_root / "summary.json",
        {
            "schema_version": 1,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "dataset": "SWE-bench_Lite",
            "instances_per_model": 300,
            "execution_transport": "buildkit",
            "models": models,
            "all_terminal": all(value["terminal"] == 300 for value in models.values()),
            "all_binary": all_binary,
        },
    )
    if all_binary:
        (eval_root / "OFFICIAL_COMPLETE").touch()
    atomic_json(
        REPAIR / "COMPLETE.json",
        {"instance_id": INSTANCE, "resolved": resolved, "report": str(report_path), **audit},
    )
    print(json.dumps({"instance_id": INSTANCE, "resolved": resolved, **audit}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
