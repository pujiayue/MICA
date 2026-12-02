#!/usr/bin/env python3
"""Evaluate one SWE-bench prediction through the official image and grader.

This transport is used only when the platform DinD crashes on every
``POST /containers/create`` request.  BuildKit still runs each command in the
same official instance image.  The generated eval script and the report parser
come directly from the installed SWE-bench harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from swebench.harness.grading import get_eval_report
import swebench.harness.test_spec.test_spec as test_spec_module
from swebench.harness.test_spec.test_spec import TestSpec


TRANSPORT = "buildkit_no_container_create"
TIMEOUT_RETURN_CODES = {124, 137}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_prediction(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"expected exactly one prediction in {path}")
    return rows[0]


def read_instance(path: Path, instance_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list in {path}")
    matches = [row for row in payload if row.get("instance_id") == instance_id]
    if len(matches) != 1:
        raise ValueError(f"expected one dataset row for {instance_id}, got {len(matches)}")
    return matches[0]


def make_offline_evaluation_spec(instance: dict[str, Any]) -> TestSpec:
    """Create the official eval/grading spec without rebuilding its environment.

    Some SWE-bench Python specs fetch requirements from GitHub while generating
    the environment installation script.  The evaluator uses an already-built
    official instance image, so that script is never executed or inspected.
    Skipping only its generation keeps the official eval script and grading
    fields deterministic and removes an unnecessary network dependency.
    """

    original = test_spec_module.make_env_script_list
    test_spec_module.make_env_script_list = lambda *_args, **_kwargs: []
    try:
        return test_spec_module.make_test_spec(instance, namespace="swebench")
    finally:
        test_spec_module.make_env_script_list = original


def runner_script(timeout: int) -> str:
    return f"""#!/bin/bash
set -uo pipefail

artifact_root=/tmp/mica-eval-artifacts
patch_file=/tmp/mica-model.patch
eval_file=/tmp/mica-eval.sh
mkdir -p "$artifact_root"
cd /testbed

applied=0
: > "$artifact_root/apply_patch.log"
if git apply --verbose "$patch_file" >> "$artifact_root/apply_patch.log" 2>&1; then
  applied=1
elif git apply --verbose --reject "$patch_file" >> "$artifact_root/apply_patch.log" 2>&1; then
  applied=1
elif patch --batch --fuzz=5 -p1 -i "$patch_file" >> "$artifact_root/apply_patch.log" 2>&1; then
  applied=1
fi
printf '%s\n' "$applied" > "$artifact_root/patch_applied"

if [[ "$applied" != 1 ]]; then
  printf '%s\n' '>>>>> Patch Apply Failed' > "$artifact_root/test_output.txt"
  printf '%s\n' 0 > "$artifact_root/eval_exit_code"
  printf '%s\n' 0 > "$artifact_root/runtime_seconds"
  exit 0
fi

git -c core.fileMode=false diff > "$artifact_root/git_diff_before.txt" 2>&1 || true
started=$(date +%s)
set +e
timeout --signal=TERM --kill-after=30s {timeout}s /bin/bash "$eval_file" \
  > "$artifact_root/test_output.txt" 2>&1
eval_rc=$?
set -e
finished=$(date +%s)
printf '%s\n' "$eval_rc" > "$artifact_root/eval_exit_code"
printf '%s\n' "$((finished - started))" > "$artifact_root/runtime_seconds"
git -c core.fileMode=false diff > "$artifact_root/git_diff_after.txt" 2>&1 || true
exit 0
"""


def dockerfile() -> str:
    return """ARG INSTANCE_IMAGE
FROM ${INSTANCE_IMAGE} AS evaluation
USER root
COPY model.patch /tmp/mica-model.patch
COPY eval.sh /tmp/mica-eval.sh
COPY run_eval.sh /tmp/mica-run-eval.sh
RUN /bin/bash /tmp/mica-run-eval.sh

FROM scratch AS export
COPY --from=evaluation /tmp/mica-eval-artifacts/ /
"""


def prepare_context(
    context: Path,
    prediction: dict[str, Any],
    test_spec: TestSpec,
    timeout: int,
) -> None:
    context.mkdir(parents=True, exist_ok=True)
    (context / "Dockerfile").write_text(dockerfile())
    (context / "model.patch").write_text(str(prediction.get("model_patch") or ""))
    (context / "eval.sh").write_text(test_spec.eval_script)
    (context / "run_eval.sh").write_text(runner_script(timeout))


def copy_artifact(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def run(args: argparse.Namespace) -> int:
    prediction = read_prediction(args.prediction)
    if prediction.get("instance_id") != args.instance_id:
        raise ValueError("prediction instance ID does not match --instance-id")
    instance = read_instance(args.dataset_json, args.instance_id)
    test_spec = make_offline_evaluation_spec(instance)
    if test_spec.instance_image_key != args.instance_image:
        raise ValueError(
            f"official image mismatch: spec={test_spec.instance_image_key} "
            f"provided={args.instance_image}"
        )

    model = str(prediction.get("model_name_or_path") or "None").replace("/", "__")
    log_dir = args.case_root / "logs" / "run_evaluation" / args.run_id / model / args.instance_id
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = log_dir / "report.json"
    test_output_path = log_dir / "test_output.txt"
    instance_log_path = log_dir / "run_instance.log"
    if report_path.is_file():
        return 0

    digest = hashlib.sha256(
        json.dumps(prediction, sort_keys=True).encode()
    ).hexdigest()
    attempt_id = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    attempt_root = args.case_root / "buildkit_attempts" / attempt_id
    context = attempt_root / "context"
    artifacts = attempt_root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    prepare_context(context, prediction, test_spec, args.timeout)

    environment = os.environ.copy()
    environment.update(
        {
            "DOCKER_HOST": args.docker_host,
            "DOCKER_API_VERSION": "1.45",
            "DOCKER_BUILDKIT": "1",
        }
    )
    command = [
        "docker",
        "build",
        "--no-cache",
        "--network=host",
        "--progress=plain",
        "--build-arg",
        f"INSTANCE_IMAGE={args.instance_image}",
        "--output",
        f"type=local,dest={artifacts}",
        "-f",
        str(context / "Dockerfile"),
        str(context),
    ]
    build_log = attempt_root / "buildkit.stdout.log"
    returncode = 124
    started = time.monotonic()
    with build_log.open("w") as output:
        try:
            completed = subprocess.run(
                command,
                env=environment,
                text=True,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=args.timeout + 900,
                check=False,
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            output.write("\nBuildKit outer timeout expired\n")
    elapsed = time.monotonic() - started

    required = [
        artifacts / "patch_applied",
        artifacts / "eval_exit_code",
        artifacts / "test_output.txt",
    ]
    if returncode != 0 or not all(path.is_file() for path in required):
        atomic_json(
            attempt_root / "transport_error.json",
            {
                "instance_id": args.instance_id,
                "transport": TRANSPORT,
                "docker_build_returncode": returncode,
                "elapsed_seconds": elapsed,
                "required_artifacts_present": {
                    path.name: path.is_file() for path in required
                },
                "build_log": str(build_log),
            },
        )
        return 20

    copy_artifact(artifacts / "test_output.txt", test_output_path)
    copy_artifact(artifacts / "apply_patch.log", log_dir / "apply_patch.log")
    for name in ("git_diff_before.txt", "git_diff_after.txt"):
        source = artifacts / name
        if source.is_file():
            copy_artifact(source, log_dir / name)

    patch_applied = (artifacts / "patch_applied").read_text().strip() == "1"
    try:
        eval_returncode = int((artifacts / "eval_exit_code").read_text().strip())
    except ValueError:
        eval_returncode = 255
    metadata = {
        "schema_version": 1,
        "instance_id": args.instance_id,
        "model_name_or_path": prediction.get("model_name_or_path"),
        "prediction_sha256": digest,
        "transport": TRANSPORT,
        "official_instance_image": args.instance_image,
        "official_test_spec": True,
        "environment_script_generation_skipped": True,
        "official_eval_script": True,
        "official_grading_parser": True,
        "patch_applied": patch_applied,
        "eval_returncode": eval_returncode,
        "elapsed_seconds": elapsed,
        "build_log": str(build_log),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(log_dir / "transport.json", metadata)
    instance_log_path.write_text(json.dumps(metadata, indent=2) + "\n")

    if not patch_applied:
        return 21
    if eval_returncode in TIMEOUT_RETURN_CODES:
        return 22

    from official_log_encoding import readable_test_log

    report = get_eval_report(
        test_spec=test_spec,
        prediction=prediction,
        test_log_path=str(readable_test_log(test_output_path)),
        include_tests_status=True,
    )
    atomic_json(report_path, report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--case-root", required=True, type=Path)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--instance-image", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--docker-host", required=True)
    parser.add_argument("--timeout", required=True, type=int)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
