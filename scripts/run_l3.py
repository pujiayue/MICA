"""One independent SWE trajectory per task, with or without a frozen prefix."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def valid(row):
    return (
        row.get("generation_complete") is True
        and bool((row.get("final_patch") or "").strip())
        and row.get("syntax_error") is None
        and not row.get("infrastructure_error")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("select", "config", "tasks", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--benchmark", choices=["swebench_lite", "swebench_verified"], required=True)
    p.add_argument(
        "--source",
        choices=["Base", "own", "shared", "AgentTracer", "LLMJudge", "AdaMAST"],
        required=True,
    )
    p.add_argument("--library-dir", type=Path)
    a = p.parse_args()
    ids = a.select.read_text().split()
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+__[A-Za-z0-9_.-]+", i) for i in ids)
    ):
        p.error("expected unique SWE task IDs")
    files = [a.select, a.config, a.tasks]
    if a.source == "Base":
        if a.library_dir:
            p.error("Base has no experience library")
    else:
        if not a.library_dir:
            p.error("experience library required")
        manifest = a.library_dir / "manifest.json"
        if set(ids).intersection(json.loads(manifest.read_text())["source_task_ids"]):
            p.error("source/test overlap")
        files.extend(
            [manifest, a.library_dir / "library.json", a.library_dir / "source_evidence.jsonl"]
        )
    root = a.output_dir
    root.mkdir(parents=True, exist_ok=True)
    signature = dict(
        protocol="single-trajectory-v1",
        benchmark=a.benchmark,
        source=a.source,
        hashes=[hashlib.sha256(path.read_bytes()).hexdigest() for path in files],
    )
    receipt = root / "config_hashes.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != signature:
            p.error("incompatible output directory")
    else:
        with receipt.open("x") as f:
            json.dump(signature, f)
    predictions, outcomes = [], []
    for case in ids:
        folder = root / case
        result = folder / "result.json"
        if not result.exists():
            folder.mkdir(parents=True, exist_ok=False)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("run_l3_v3_case.py")),
                    "--config",
                    str(a.config),
                    "--tasks",
                    str(a.tasks),
                    "--task-id",
                    case,
                    *(["--library-dir", str(a.library_dir)] if a.library_dir else []),
                    "--output-dir",
                    str(folder),
                    "--source",
                    a.source,
                    "--benchmark",
                    a.benchmark,
                ],
                check=True,
            )
        row = json.loads(result.read_text())
        if (
            row["task_id"] != case
            or row["source"] != a.source
            or row["benchmark"] != a.benchmark
            or row.get("infrastructure_error")
            or row.get("runner_error")
        ):
            raise RuntimeError(f"inspect worker state: {result}")
        if valid(row):
            predictions.append(
                dict(
                    instance_id=case,
                    model_patch=row["final_patch"],
                    model_name_or_path="MIRCA-" + a.source,
                )
            )
            status, reason = "pending_eval", None
        elif row.get("final_failure_reason") in {"empty_patch", "invalid_python"}:
            status, reason = "unresolved", row["final_failure_reason"]
        else:
            raise RuntimeError(f"unknown terminal state: {result}")
        outcomes.append(dict(instance_id=case, status=status, reason=reason, official_status=None))
    for name, records in [("predictions", predictions), ("generation_status", outcomes)]:
        (root / (name + ".jsonl")).write_text("".join(json.dumps(x) + "\n" for x in records))


if __name__ == "__main__":
    main()
