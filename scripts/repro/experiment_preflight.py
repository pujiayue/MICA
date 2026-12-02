#!/usr/bin/env python3
"""Fail-closed per-experiment checks before GPU work is launched."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from paths import LOG_ROOT, REPO_ROOT, ensure_runtime_dirs


NO_FEEDBACK_METHODS = {"base", "act_only", "agentracer", "llm_judge", "adamast"}


def load_ids(path: Path) -> list[str]:
    text = path.read_text()
    if path.suffix == ".json":
        value = json.loads(text)
        if not isinstance(value, list):
            raise ValueError("JSON select must contain a list")
        return [str(item) for item in value]
    return [line.strip() for line in text.splitlines() if line.strip()]


def model_health(url: str, api_key: str) -> str | None:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with opener.open(request, timeout=10) as response:
            payload = json.loads(response.read())
        if not payload.get("data"):
            return "model endpoint returned no served models"
    except Exception as exc:
        return f"model endpoint unhealthy: {exc}"
    return None


def duplicate_writers(output: Path) -> list[int]:
    owners = []
    for cmdline_path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = [part.decode(errors="replace") for part in
                    cmdline_path.read_bytes().split(b"\0") if part]
        except (OSError, PermissionError):
            continue
        if "benchmarks.swebench.run_infer" not in argv:
            continue
        try:
            candidate = Path(argv[argv.index("--output-dir") + 1]).resolve()
        except (ValueError, IndexError):
            continue
        if candidate == output:
            owners.append(int(cmdline_path.parent.name))
    return owners


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model-url", default=os.getenv("MICA_LLM_BASE_URL", "http://127.0.0.1:8010/v1"))
    parser.add_argument("--api-key", default=os.getenv("MICA_LLM_API_KEY", "token-mica"))
    parser.add_argument("--gpus", default=os.getenv("MICA_EXPECTED_GPUS", ""))
    parser.add_argument("--feedback-rewind", action="store_true")
    args = parser.parse_args()

    ensure_runtime_dirs()
    errors: list[str] = []
    select = Path(args.select)
    if not select.is_absolute():
        select = (REPO_ROOT / select).resolve()
    output = Path(args.output_root)
    if not output.is_absolute():
        output = (REPO_ROOT / output).resolve()

    try:
        ids = load_ids(select)
        if not ids or len(ids) != len(set(ids)):
            errors.append(f"select is empty or has duplicates: {len(ids)} rows")
    except Exception as exc:
        ids = []
        errors.append(f"invalid select: {exc}")

    method = args.method.lower().replace("-", "_")
    if method in NO_FEEDBACK_METHODS and args.feedback_rewind:
        errors.append(f"{method} must not receive feedback or rewind")
    if method in NO_FEEDBACK_METHODS and any(
        token in os.getenv("MICA_EXPERIMENT_COMMAND", "")
        for token in ("--feedback-baseline", "run_ca_rewind_loop", "--rewind-output-dir")
    ):
        errors.append(f"{method} command contains a feedback/rewind stage")

    health_error = model_health(args.model_url, args.api_key)
    if health_error:
        errors.append(health_error)
    for name in ("MICA_OFFLINE_BUILD", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.getenv(name) != "1":
            errors.append(f"{name}=1 is required for a formal run")

    if not shutil.which("docker"):
        errors.append("docker executable is missing")
    else:
        check = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10, check=False)
        if check.returncode:
            errors.append("Docker daemon is unavailable")
        lock = REPO_ROOT / "runtime/manifests/docker-images.lock.json"
        if not lock.is_file():
            errors.append("Docker image lock is missing; run bootstrap_online.sh")

    if args.gpus:
        try:
            rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()
            memory = {int(row.split(",")[0]): int(row.split(",")[1]) for row in rows}
            for gpu in (int(item) for item in args.gpus.split(",")):
                if memory.get(gpu, 0) < 1024:
                    errors.append(f"GPU{gpu} has no loaded model allocation")
        except Exception as exc:
            errors.append(f"GPU inspection failed: {exc}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 120 * 1024**3:
        errors.append(f"output filesystem has less than 120 GiB free: {output.parent}")
    owners = duplicate_writers(output)
    if owners:
        errors.append("output already has an active generation writer: " + ",".join(map(str, owners)))

    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "fail" if errors else "ok",
        "method": method,
        "select": str(select),
        "select_count": len(ids),
        "output_root": str(output),
        "model_url": args.model_url,
        "gpus": args.gpus,
        "errors": errors,
    }
    report_dir = LOG_ROOT / "preflight"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{method}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
