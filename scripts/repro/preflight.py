#!/usr/bin/env python3
"""Fail-fast checks for code, data, model service, Docker and offline assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from paths import DATA_ROOT, REPO_ROOT, ensure_runtime_dirs
from policy import dataset_config, load_protocol


def command_ok(command: list[str], timeout: int = 30) -> tuple[bool, str]:
    try:
        run = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return run.returncode == 0, (run.stdout + run.stderr).strip()[-1000:]


def check_splits(dataset: str | None = None) -> list[str]:
    errors: list[str] = []
    split_manifests = (
        REPO_ROOT / "data/splits/gaia_protocol_20260826/manifest.json",
        REPO_ROOT / "data/splits/skills_train_mini50_protocol_20260824/manifest.json",
    )
    frozen: dict[str, dict[str, object]] = {}
    for manifest_path in split_manifests:
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        configs = (
            list(manifest["datasets"].values())
            if isinstance(manifest.get("datasets"), dict)
            else [manifest]
        )
        for config in configs:
            for item in (config.get("splits") or config).values():
                if isinstance(item, dict) and isinstance(item.get("path"), str):
                    frozen[str(item["path"])] = item

    protocol = load_protocol()
    suites = {dataset} if dataset else {"swe_lite", "swe_verified"}
    if dataset is None and split_manifests[0].is_file():
        suites.add("gaia")
    for name, config in protocol["datasets"].items():
        if name not in suites or not config.get("enabled", False):
            continue
        seen: dict[str, set[str]] = {}
        for key, value in config.items():
            if not key.startswith("paper_") or not key.endswith("_ids"):
                continue
            split = key.removeprefix("paper_").removesuffix("_ids")
            path = REPO_ROOT / str(value)
            if not path.is_file():
                errors.append(f"missing split: {name}.{split}: {path}")
                continue
            ids = {line.strip() for line in path.read_text().splitlines() if line.strip()}
            seen[split] = ids
            expected_count = config.get(f"paper_{split}_count")
            if expected_count is not None and len(ids) != int(expected_count):
                errors.append(f"split count mismatch: {name}.{split}")
            item = frozen.get(str(value))
            if item is None:
                errors.append(f"split absent from frozen manifest: {name}.{split}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != item.get("sha256") or len(ids) != int(item.get("count", -1)):
                errors.append(f"split hash mismatch: {name}.{split}")
        split_names = sorted(seen)
        for index, left in enumerate(split_names):
            for right in split_names[index + 1:]:
                if seen[left] & seen[right]:
                    errors.append(f"split overlap: {name}.{left}/{right}")
    return errors


def check_model(url: str) -> str | None:
    request = urllib.request.Request(f"{url.rstrip('/')}/models")
    if api_key := os.getenv("MICA_LLM_API_KEY"):
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status != 200:
                return f"model endpoint returned HTTP {response.status}"
            json.loads(response.read())
    except Exception as exc:
        return f"model endpoint unhealthy: {exc}"
    return None


def check_docker() -> list[str]:
    errors: list[str] = []
    ok, detail = command_ok(["docker", "info", "--format", "{{json .ServerVersion}}"])
    if not ok:
        return [f"Docker daemon unavailable: {detail}"]
    ok, docker_root = command_ok(["docker", "info", "--format", "{{.DockerRootDir}}"])
    if ok and docker_root:
        try:
            free_gib = shutil.disk_usage(docker_root.strip()).free / 1024**3
            if free_gib < 120:
                errors.append(f"Docker storage has only {free_gib:.1f} GiB free; 120 GiB required")
        except OSError as exc:
            errors.append(f"cannot inspect Docker storage: {exc}")
    lock = REPO_ROOT / "runtime/manifests/docker-images.lock.json"
    if not lock.is_file():
        return ["missing runtime/manifests/docker-images.lock.json; run bootstrap_online.sh"]
    for item in json.loads(lock.read_text()).get("images", []):
        ok, _ = command_ok(["docker", "image", "inspect", item["id"]])
        if not ok:
            errors.append(f"locked Docker image missing: {item['reference']} ({item['id']})")
    return errors


def check_dataset(name: str) -> list[str]:
    config = dataset_config(name)
    path = DATA_ROOT / name / "manifest.json"
    if not path.is_file():
        return [f"dataset not bootstrapped: {name}: {path}"]
    manifest = json.loads(path.read_text())
    errors = []
    if manifest.get("source") != config.get("source"):
        errors.append(f"dataset source mismatch: {name}")
    for item in manifest.get("files", []):
        payload = REPO_ROOT / item["path"]
        if not payload.is_file():
            errors.append(f"dataset payload missing: {item['path']}")
        elif hashlib.sha256(payload.read_bytes()).hexdigest() != item["sha256"]:
            errors.append(f"dataset payload hash mismatch: {item['path']}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("code", "generation", "evaluation", "all"), default="all")
    parser.add_argument("--dataset", choices=("swe_lite", "swe_verified", "gaia"))
    parser.add_argument("--model-url", default=os.getenv("MICA_LLM_BASE_URL", "http://127.0.0.1:8010/v1"))
    args = parser.parse_args()
    ensure_runtime_dirs()
    errors: list[str] = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"Python 3.12 required, found {sys.version.split()[0]}")
    if not (REPO_ROOT / "uv.lock").is_file() or not (REPO_ROOT / "pyproject.toml").is_file():
        errors.append("release lock files are missing")
    errors.extend(check_splits(args.dataset))
    protocol_text = json.dumps(load_protocol())
    for forbidden in load_protocol().get("forbidden_sources", []):
        # Forbidden strings are allowed only in the deny-list and explanatory reason.
        if protocol_text.count(forbidden) < 1:
            errors.append(f"invalid forbidden-source policy: {forbidden}")
    if args.profile in {"generation", "evaluation", "all"}:
        if not shutil.which("docker"):
            errors.append("docker executable is missing")
        else:
            errors.extend(check_docker())
        if args.dataset:
            errors.extend(check_dataset(args.dataset))
    if args.profile in {"generation", "all"}:
        model_error = check_model(args.model_url)
        if model_error:
            errors.append(model_error)
    result = {"status": "fail" if errors else "ok", "profile": args.profile, "errors": errors}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
