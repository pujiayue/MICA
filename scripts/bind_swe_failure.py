"""Bind a completed actor trace to an external SWE-bench negative verdict."""

import argparse
import hashlib
import json
from pathlib import Path


def bind(trace: Path, report: Path, output: Path):
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    if not rows or rows[0].get("record_type") != "meta" or rows[-1].get("record_type") != "finish":
        raise ValueError("incomplete actor trace")
    if (
        sum(r.get("record_type") == "meta" for r in rows) != 1
        or sum(r.get("record_type") == "finish" for r in rows) != 1
    ):
        raise ValueError("one trajectory per file is required")
    task = rows[0]["task_id"]
    final = rows[-1]
    if not task or final.get("error") or not (final.get("final_patch") or "").strip():
        raise ValueError("a completed actor patch is required")
    grade = json.loads(report.read_text())[task]
    if (
        grade.get("resolved") is not False
        or grade.get("patch_successfully_applied") is not True
        or grade.get("patch_exists") is not True
    ):
        raise ValueError("expected an applied patch with an external unresolved verdict")
    patch = (report.parent / "patch.diff").read_bytes()
    if patch != final["final_patch"].encode("utf-8"):
        raise ValueError("graded patch differs from the trace")
    receipt = output.with_suffix(output.suffix + ".receipt")
    if output.exists() or receipt.exists():
        raise FileExistsError("choose a fresh output path")
    # Record the original transport-level flag privately. Never add grader contents
    # or evaluator paths to an actor or locator message.
    evidence = dict(
        task_id=task,
        trajectory_id=rows[0]["trajectory_id"],
        session_completed=final.get("success"),
        resolved=False,
        patch_sha256=hashlib.sha256(patch).hexdigest(),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    )
    final["success"] = False
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    evidence["output_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with receipt.open("x", encoding="utf-8") as out:
        json.dump(evidence, out, indent=2)
    with output.open("x", encoding="utf-8") as out:
        out.write(text)
    return evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["trajectory", "report", "output"]:
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    try:
        bind(args.trajectory, args.report, args.output)
    except (KeyError, ValueError, OSError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
