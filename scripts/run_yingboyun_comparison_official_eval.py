#!/usr/bin/env python3
"""Durably evaluate comparison-method predictions on a frozen SWE-bench subset."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


TERMINAL_STATES = {"resolved", "unresolved", "eval_error"}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def safe_id(instance_id: str) -> str:
    return instance_id.replace("__", "--").replace("/", "_")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object JSONL row in {path}")
        rows.append(value)
    return rows


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        values = json.loads(path.read_text())
        if not isinstance(values, list):
            raise ValueError(f"expected a JSON list of task IDs: {path}")
        ids = [str(value) for value in values]
    else:
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"expected non-empty unique task IDs: {path}")
    return ids


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        values = line.split("\t")
        row = dict(zip(header, values, strict=True))
        rows[row["instance_id"]] = row
    return rows


class OfficialEvaluator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.ids = read_ids(args.master_select)
        self.image_rows = read_manifest(args.image_manifest)
        missing_images = set(self.ids) - set(self.image_rows)
        if missing_images:
            raise ValueError(
                f"image manifest lacks {len(missing_images)} selected cases"
            )
        self.models: dict[str, dict[str, dict[str, Any]]] = {}
        for model in args.model:
            path = args.predictions_root / model / "predictions.jsonl"
            rows = read_jsonl(path)
            by_id = {str(row.get("instance_id")): row for row in rows}
            if set(by_id) != set(self.ids) or len(rows) != len(self.ids):
                raise ValueError(f"prediction denominator mismatch: {path}")
            if {str(row.get("model_name_or_path")) for row in rows} != {model}:
                raise ValueError(f"prediction model identity mismatch: {path}")
            self.models[model] = by_id
        self.docker_lock = threading.Lock()
        self.summary_lock = threading.Lock()
        self.runtime_lock_path = os.environ.get("MICA_DIND_RUNTIME_LOCK", "").strip()
        # Yingboyun exposes one fragile DinD sidecar to both CPU official
        # evaluation and GPU feedback runners.  Yield outside the DinD lease
        # between official cases so already-waiting GPU workers are not
        # repeatedly starved by the evaluator reacquiring the same lock.
        self.intercase_yield_seconds = max(
            0.0, float(os.environ.get("MICA_DIND_INTERCASE_YIELD_SECONDS", "0"))
        )
        self.env = os.environ.copy()
        self.env.update(
            {
                "DOCKER_HOST": args.docker_host,
                "DOCKER_API_VERSION": "1.45",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "true",
                "MICA_DOCKER_CLIENT_TIMEOUT": "600",
                "MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE": "1",
            }
        )

    @contextlib.contextmanager
    def external_dind_lease(self):
        """Coordinate this evaluator with GPU runners sharing one DinD sidecar."""
        if not self.runtime_lock_path:
            yield
            return
        path = Path(self.runtime_lock_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def docker(self, *command: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["docker", *command],
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )

    def daemon_id(self) -> str:
        try:
            result = self.docker("info", "--format", "{{.ID}}", timeout=8)
        except subprocess.TimeoutExpired:
            return ""
        return result.stdout.strip() if result.returncode == 0 else ""

    def image_exists(self, image: str) -> bool:
        try:
            return self.docker("image", "inspect", image, timeout=15).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def archive_for(self, instance_id: str) -> Path:
        row = self.image_rows[instance_id]
        archive = self.args.image_root / row["tar_name"]
        if not archive.is_file():
            raise FileNotFoundError(archive)
        expected_file = archive.with_name(archive.name + ".sha256")
        verified_file = archive.with_name(archive.name + ".server_verified.sha256")
        expected = expected_file.read_text().split()[0]
        verified = verified_file.read_text().split()[0]
        if expected != verified:
            raise ValueError(f"unverified official image archive: {archive}")
        valid_marker = archive.with_name(archive.name + ".docker_archive_valid")
        if valid_marker.is_file():
            return archive
        recovered = self.args.image_root / ".recovered" / archive.name
        if not recovered.is_file():
            raise FileNotFoundError(f"missing recovered Docker archive: {recovered}")
        return recovered

    def ensure_image(self, instance_id: str) -> tuple[str, str, str]:
        row = self.image_rows[instance_id]
        remote = row["remote_image"]
        local = row["local_image"]
        with self.docker_lock:
            daemon = self.daemon_id()
            if not daemon:
                raise RuntimeError("DinD unavailable before official image load")
            if not self.image_exists(remote) and not self.image_exists(local):
                archive = self.archive_for(instance_id)
                log_path = self.args.output_root / "image-load.log"
                with log_path.open("a") as log:
                    log.write(
                        f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] "
                        f"LOAD instance={instance_id} daemon={daemon} archive={archive}\n"
                    )
                    log.flush()
                    completed = subprocess.run(
                        ["docker", "load", "-i", str(archive)],
                        env=self.env,
                        text=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=3600,
                        check=False,
                    )
                if completed.returncode != 0:
                    raise RuntimeError(f"docker load failed rc={completed.returncode}")
            if self.image_exists(remote) and not self.image_exists(local):
                result = self.docker("tag", remote, local, timeout=30)
                if result.returncode != 0:
                    raise RuntimeError(f"failed to tag local official image: {result.stdout}")
            if self.image_exists(local) and not self.image_exists(remote):
                result = self.docker("tag", local, remote, timeout=30)
                if result.returncode != 0:
                    raise RuntimeError(f"failed to tag remote official image: {result.stdout}")
            if not self.image_exists(remote):
                raise RuntimeError(f"official image missing after load: {remote}")
            return daemon, remote, local

    def model_root(self, model: str) -> Path:
        return self.args.output_root / "models" / model

    def status_path(self, model: str, instance_id: str) -> Path:
        return self.model_root(model) / "status" / f"{instance_id}.json"

    def read_status(self, model: str, instance_id: str) -> dict[str, Any] | None:
        path = self.status_path(model, instance_id)
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return value if value.get("status") in TERMINAL_STATES else None

    def attempt_path(self, model: str, instance_id: str) -> Path:
        return self.model_root(model) / "attempts" / f"{instance_id}.count"

    def attempts(self, model: str, instance_id: str) -> int:
        path = self.attempt_path(model, instance_id)
        try:
            return int(path.read_text().strip())
        except (OSError, ValueError):
            return 0

    def record_attempt(self, model: str, instance_id: str, attempts: int) -> None:
        path = self.attempt_path(model, instance_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        temporary.write_text(f"{attempts}\n")
        temporary.replace(path)

    def evaluate_model(
        self,
        model: str,
        instance_id: str,
        prediction: dict[str, Any],
        daemon_before: str,
        remote_image: str,
    ) -> None:
        if self.read_status(model, instance_id) is not None:
            return
        patch = str(prediction.get("model_patch") or "")
        if not patch.strip():
            atomic_json(
                self.status_path(model, instance_id),
                {
                    "instance_id": instance_id,
                    "status": "unresolved",
                    "resolved": False,
                    "official_harness_completed": False,
                    "official_test_spec_and_grading_completed": False,
                    "official_classification": "empty_patch",
                    "execution_transport": self.args.transport,
                    "model_name_or_path": model,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
            return

        prediction_digest = hashlib.sha256(
            json.dumps(prediction, sort_keys=True).encode()
        ).hexdigest()
        run_id = f"{model}-{safe_id(instance_id)}-{prediction_digest[:12]}"
        case_root = self.model_root(model) / "cases" / safe_id(instance_id)
        case_root.mkdir(parents=True, exist_ok=True)
        prediction_path = case_root / "prediction.jsonl"
        prediction_path.write_text(json.dumps(prediction, ensure_ascii=False) + "\n")
        stdout_path = case_root / "harness.stdout.log"
        command = [
            str(self.args.python),
        ]
        if self.args.transport == "docker":
            command.extend(
                [
                    "-m",
                    "swebench.harness.run_evaluation",
                    "--dataset_name",
                    str(self.args.dataset_json),
                    "--split",
                    "test",
                    "--predictions_path",
                    str(prediction_path),
                    "--instance_ids",
                    instance_id,
                    "--max_workers",
                    "1",
                    "--timeout",
                    str(self.args.timeout),
                    "--run_id",
                    run_id,
                    "--namespace",
                    "swebench",
                    "--cache_level",
                    "instance",
                    "--clean",
                    "False",
                    "--force_rebuild",
                    "False",
                    "--report_dir",
                    str(case_root),
                ]
            )
        else:
            command.extend(
                [
                    str(self.args.buildkit_worker),
                    "--dataset-json",
                    str(self.args.dataset_json),
                    "--prediction",
                    str(prediction_path),
                    "--case-root",
                    str(case_root),
                    "--instance-id",
                    instance_id,
                    "--instance-image",
                    remote_image,
                    "--run-id",
                    run_id,
                    "--docker-host",
                    self.args.docker_host,
                    "--timeout",
                    str(self.args.timeout),
                ]
            )
        returncode = 124
        try:
            with stdout_path.open("a") as output:
                completed = subprocess.run(
                    command,
                    cwd=case_root,
                    env=self.env,
                    text=True,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=self.args.timeout + 600,
                    check=False,
                )
                returncode = completed.returncode
        except subprocess.TimeoutExpired:
            with stdout_path.open("a") as output:
                output.write("\nouter evaluator timeout expired\n")

        report_path = (
            case_root
            / "logs"
            / "run_evaluation"
            / run_id
            / model.replace("/", "__")
            / instance_id
            / "report.json"
        )
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            resolved = bool((report.get(instance_id) or {}).get("resolved"))
            atomic_json(
                self.status_path(model, instance_id),
                {
                    "instance_id": instance_id,
                    "status": "resolved" if resolved else "unresolved",
                    "resolved": resolved,
                    "official_harness_completed": self.args.transport == "docker",
                    "official_test_spec_and_grading_completed": True,
                    "execution_transport": self.args.transport,
                    "official_report": str(report_path),
                    "model_name_or_path": model,
                    "prediction_sha256": prediction_digest,
                    "run_id": run_id,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
            return

        # The BuildKit worker returns 21 only when the model patch itself
        # cannot be applied to the official instance image.  This is a valid
        # negative model outcome, not an infrastructure/evaluator failure.
        # Classify it as unresolved so a deterministic bad patch does not
        # leave an otherwise complete official evaluation in eval_error.
        if self.args.transport == "buildkit" and returncode == 21:
            atomic_json(
                self.status_path(model, instance_id),
                {
                    "instance_id": instance_id,
                    "status": "unresolved",
                    "resolved": False,
                    "official_harness_completed": False,
                    "official_test_spec_and_grading_completed": False,
                    "official_patch_application_completed": True,
                    "terminal_reason": "model_patch_apply_failed",
                    "execution_transport": self.args.transport,
                    "model_name_or_path": model,
                    "prediction_sha256": prediction_digest,
                    "run_id": run_id,
                    "returncode": returncode,
                    "log": str(stdout_path),
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
            return

        daemon_after = self.daemon_id()
        infrastructure_failure = (
            not daemon_after
            or daemon_after != daemon_before
            or not self.image_exists(remote_image)
        )
        if infrastructure_failure:
            return
        attempts = self.attempts(model, instance_id) + 1
        self.record_attempt(model, instance_id, attempts)
        if attempts >= self.args.max_eval_attempts:
            atomic_json(
                self.status_path(model, instance_id),
                {
                    "instance_id": instance_id,
                    "status": "eval_error",
                    "resolved": False,
                    "official_harness_completed": False,
                    "official_test_spec_and_grading_completed": False,
                    "execution_transport": self.args.transport,
                    "model_name_or_path": model,
                    "prediction_sha256": prediction_digest,
                    "run_id": run_id,
                    "returncode": returncode,
                    "attempts": attempts,
                    "log": str(stdout_path),
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )

    def cleanup_image(self, remote: str, local: str) -> None:
        with self.docker_lock:
            # A global BuildKit prune after every case can block for the full
            # 30-minute timeout and competes with concurrent MICA workspace
            # exports on the same Yingboyun DinD daemon. Keep shared layers
            # during the run; the host has a multi-terabyte DinD volume and a
            # final maintenance prune can be performed after both pipelines.
            if (
                self.args.transport == "buildkit"
                and os.environ.get("MICA_SKIP_PER_CASE_BUILDER_PRUNE", "1") != "1"
            ):
                try:
                    self.docker("builder", "prune", "--force", timeout=120)
                except subprocess.TimeoutExpired:
                    pass
            for image in (remote, local):
                try:
                    self.docker("image", "rm", image, timeout=120)
                except subprocess.TimeoutExpired:
                    pass

    def process_case(self, instance_id: str) -> None:
        if all(self.read_status(model, instance_id) for model in self.models):
            return

        # Empty patches are deterministically unresolved and do not need an
        # official image load.  Recording them first avoids needless DinD I/O
        # while preserving the evaluator's existing classification semantics.
        for model, predictions in self.models.items():
            if self.read_status(model, instance_id) is not None:
                continue
            prediction = predictions[instance_id]
            if not str(prediction.get("model_patch") or "").strip():
                self.evaluate_model(model, instance_id, prediction, "", "")
        if all(self.read_status(model, instance_id) for model in self.models):
            with self.summary_lock:
                self.write_summary()
            return

        # The GPU feedback runners and this CPU evaluator share Yingboyun's
        # single fragile DinD daemon.  Lease the same opt-in cross-process lock
        # for one complete official case, then release it so workloads can
        # interleave at case boundaries.
        with self.external_dind_lease():
            try:
                daemon, remote, local = self.ensure_image(instance_id)
            except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError):
                return
            # Different methods use distinct case roots, prediction digests and
            # build outputs. Share one immutable base image and its lease until
            # every method finishes, then remove the image once.
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.args.model_workers
            ) as executor:
                futures = [executor.submit(
                    self.evaluate_model, model, instance_id,
                    predictions[instance_id], daemon, remote,
                ) for model, predictions in self.models.items()]
                for future in futures:
                    future.result()
            if all(self.read_status(model, instance_id) for model in self.models):
                self.cleanup_image(remote, local)
        with self.summary_lock:
            self.write_summary()
        if self.intercase_yield_seconds:
            time.sleep(self.intercase_yield_seconds)

    def write_summary(self) -> dict[str, Any]:
        models: dict[str, dict[str, int]] = {}
        all_terminal = True
        all_binary = True
        for model in self.models:
            counts = {"resolved": 0, "unresolved": 0, "eval_error": 0, "pending": 0}
            for instance_id in self.ids:
                status = self.read_status(model, instance_id)
                state = str((status or {}).get("status") or "pending")
                counts[state if state in counts else "pending"] += 1
            counts["terminal"] = len(self.ids) - counts["pending"]
            models[model] = counts
            all_terminal = all_terminal and counts["terminal"] == len(self.ids)
            all_binary = (
                all_binary
                and counts["resolved"] + counts["unresolved"] == len(self.ids)
            )
        payload: dict[str, Any] = {
            "schema_version": 1,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "dataset": "SWE-bench_Lite",
            "instances_per_model": len(self.ids),
            "execution_transport": self.args.transport,
            "models": models,
            "all_terminal": all_terminal,
            "all_binary": all_binary,
        }
        atomic_json(self.args.output_root / "summary.json", payload)
        if all_terminal:
            (self.args.output_root / "OFFICIAL_TERMINAL").touch()
        if all_binary:
            (self.args.output_root / "OFFICIAL_COMPLETE").touch()
        return payload

    def run(self) -> int:
        self.args.output_root.mkdir(parents=True, exist_ok=True)
        while True:
            summary = self.write_summary()
            if summary["all_terminal"]:
                print(json.dumps(summary, indent=2))
                return 0 if summary["all_binary"] else 5
            pending = [
                instance_id
                for instance_id in self.ids
                if not all(self.read_status(model, instance_id) for model in self.models)
            ]
            if not self.daemon_id():
                time.sleep(self.args.retry_seconds)
                continue
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.args.workers
            ) as executor:
                list(executor.map(self.process_case, pending))
            time.sleep(self.args.retry_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-select", required=True, type=Path)
    parser.add_argument("--predictions-root", required=True, type=Path)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Prediction subdirectory/model identity; repeat for each method.",
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--dataset-json", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--docker-host", required=True)
    parser.add_argument(
        "--transport", choices=("docker", "buildkit"), default="docker"
    )
    parser.add_argument(
        "--buildkit-worker",
        type=Path,
        default=Path(__file__).with_name("run_yingboyun_lite_buildkit_case.py"),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model-workers", type=int, default=1,
                        help="Concurrent methods on the same immutable instance image")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-eval-attempts", type=int, default=3)
    parser.add_argument("--retry-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("workers must be between 1 and 4")
    if args.model_workers < 1 or args.model_workers > 2:
        parser.error("model-workers must be between 1 and 2")
    if args.transport == "buildkit" and not args.buildkit_worker.is_file():
        parser.error(f"BuildKit worker not found: {args.buildkit_worker}")
    return OfficialEvaluator(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
