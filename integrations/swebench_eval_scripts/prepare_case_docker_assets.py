#!/usr/bin/env python3
"""Prepare local Docker assets needed before running OpenHands SWE-bench cases.

This script keeps the main experiment offline with respect to Docker assets:

1. Load official SWE-bench images from local tar.gz files when needed.
2. Ensure both the local no-namespace tag and official swebench/* tag exist.
3. Vendor OpenVSCode server from an already-built OpenHands runtime image.
4. Report which cases still lack prebuilt OpenHands runtime images.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "mica_project" / "data" / "swebench_lite_image_manifest.tsv"
QUEUE = ROOT / "openhands_swebench_lite" / "runs" / "queues" / "swebench_lite_300_queue.jsonl"
IMAGE_TARS = ROOT / "swebench_lite_image_tars"
RUNTIME_MANIFEST = ROOT / "openhands_swebench_lite" / "runs" / "runtime_images" / "openhands_runtime_images.jsonl"
VENDOR_OPENVSCODE = (
    ROOT
    / "openhands_swebench_lite"
    / "vendor"
    / "openvscode-server"
    / "openvscode-server-v1.98.2-linux-x64.tar.gz"
)
OPENVSCODE_ROOT = "/openhands/.openvscode-server"
OPENVSCODE_ARCHIVE_DIR = "openvscode-server-v1.98.2-linux-x64"


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    env["NO_PROXY"] = "localhost,127.0.0.1"
    docker_host = env.get("DOCKER_HOST", "")
    docker_sock = docker_host.removeprefix("unix://") if docker_host.startswith("unix://") else ""
    if not docker_sock or not Path(docker_sock).exists():
        env["DOCKER_HOST"] = "unix:///tmp/xdg-run-1016/docker.sock"
        env["XDG_RUNTIME_DIR"] = "/tmp/xdg-run-1016"
    return env


def run(cmd: list[str], env: dict[str, str], **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, text=True, check=True, **kwargs)


def image_exists(image: str, env: dict[str, str]) -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", image],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    ).returncode == 0


def load_manifest() -> list[dict[str, str]]:
    return list(csv.DictReader(MANIFEST.open(encoding="utf-8"), delimiter="\t"))


def load_queue_ids() -> list[str]:
    if not QUEUE.exists():
        return [row["instance_id"] for row in load_manifest()]
    ids: list[str] = []
    for line in QUEUE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(json.loads(line)["instance_id"])
    return ids


def prepare_official_images(env: dict[str, str], limit: int = 0) -> list[str]:
    missing: list[str] = []
    rows = load_manifest()
    if limit:
        rows = rows[:limit]
    for row in rows:
        instance_id = row["instance_id"]
        remote_image = row["remote_image"]
        local_image = row["local_image"]
        tar_path = IMAGE_TARS / row["tar_name"]

        has_remote = image_exists(remote_image, env)
        has_local = image_exists(local_image, env)

        if not has_remote and not has_local and tar_path.exists() and tar_path.stat().st_size > 0:
            run(["docker", "load", "-i", str(tar_path)], env=env, timeout=1800)
            has_remote = image_exists(remote_image, env)
            has_local = image_exists(local_image, env)

        if has_remote and not has_local:
            run(["docker", "tag", remote_image, local_image], env=env, timeout=120)
            has_local = True
        if has_local and not has_remote:
            run(["docker", "tag", local_image, remote_image], env=env, timeout=120)
            has_remote = True

        if not has_remote or not has_local:
            print(f"[missing] {instance_id} remote={has_remote} local={has_local} tar={tar_path}", flush=True)
            missing.append(instance_id)
        else:
            print(f"[ok] {instance_id}", flush=True)
    return missing


def runtime_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not RUNTIME_MANIFEST.exists():
        return rows
    for line in RUNTIME_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "built":
            rows[row["instance_id"]] = row
    return rows


def runtime_images(env: dict[str, str]) -> list[str]:
    images: list[str] = []
    for row in runtime_rows().values():
        image = row.get("runtime_container_image", "")
        if image and image_exists(image, env):
            images.append(image)
    if images:
        return images
    proc = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in proc.stdout.splitlines() if line.startswith("ghcr.io/openhands/runtime:oh_v")]


def vendor_openvscode(env: dict[str, str], force: bool = False) -> bool:
    if VENDOR_OPENVSCODE.exists() and VENDOR_OPENVSCODE.stat().st_size > 0 and not force:
        print(f"[ok] openvscode vendor exists: {VENDOR_OPENVSCODE}")
        return True

    images = runtime_images(env)
    if not images:
        print("[warn] no built OpenHands runtime image found; cannot vendor openvscode yet")
        return False

    image = images[0]
    VENDOR_OPENVSCODE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        container = f"mica-openvscode-vendor-{os.getpid()}"
        try:
            run(["docker", "create", "--name", container, "--entrypoint", "/bin/bash", image, "-lc", "true"], env=env, timeout=120)
            run(["docker", "cp", f"{container}:{OPENVSCODE_ROOT}", str(tmp_path / OPENVSCODE_ARCHIVE_DIR)], env=env, timeout=600)
        finally:
            subprocess.run(["docker", "rm", "-f", container], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not (tmp_path / OPENVSCODE_ARCHIVE_DIR / "bin" / "openvscode-server").exists():
            raise RuntimeError(f"runtime image does not contain expected OpenVSCode server: {image}")
        tmp_tar = VENDOR_OPENVSCODE.with_suffix(".tar.gz.tmp")
        run(["tar", "-C", str(tmp_path), "-czf", str(tmp_tar), OPENVSCODE_ARCHIVE_DIR], env=env, timeout=600)
        shutil.move(tmp_tar, VENDOR_OPENVSCODE)
    print(f"[ok] wrote openvscode vendor from {image}: {VENDOR_OPENVSCODE}")
    return True


def missing_runtime_images(env: dict[str, str]) -> list[str]:
    rows = runtime_rows()
    missing: list[str] = []
    for instance_id in load_queue_ids():
        row = rows.get(instance_id)
        image = row.get("runtime_container_image", "") if row else ""
        if not image or not image_exists(image, env):
            missing.append(instance_id)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-image-load", action="store_true")
    parser.add_argument("--skip-openvscode-vendor", action="store_true")
    parser.add_argument("--force-openvscode-vendor", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit for official image preparation")
    args = parser.parse_args()

    env = clean_env()
    image_missing: list[str] = []
    if not args.skip_image_load:
        image_missing = prepare_official_images(env, limit=args.limit)
    if not args.skip_openvscode_vendor:
        vendor_openvscode(env, force=args.force_openvscode_vendor)

    runtime_missing = missing_runtime_images(env)
    report = {
        "timestamp": datetime.now().isoformat(),
        "official_images_missing": image_missing,
        "runtime_images_missing": runtime_missing,
        "openvscode_vendor": str(VENDOR_OPENVSCODE),
        "openvscode_vendor_exists": VENDOR_OPENVSCODE.exists() and VENDOR_OPENVSCODE.stat().st_size > 0,
    }
    out = ROOT / "openhands_swebench_lite" / "runs" / "runtime_images" / "docker_assets_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"official image missing: {len(image_missing)}")
    print(f"runtime image missing : {len(runtime_missing)}")
    print(f"report: {out}")
    if image_missing:
        print("missing official images:")
        for instance_id in image_missing[:20]:
            print(f"  {instance_id}")
    if runtime_missing:
        print("missing runtime images; run prebuild_openhands_runtime_images.py")
        for instance_id in runtime_missing[:20]:
            print(f"  {instance_id}")
    if image_missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
