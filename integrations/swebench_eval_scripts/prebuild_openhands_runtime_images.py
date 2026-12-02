#!/usr/bin/env python3
"""Prebuild OpenHands runtime images for SWE-bench official eval images.

This script is intentionally separate from generation. A case is allowed into
the main experiment only after its OpenHands runtime image has been built and
verified locally.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = os.environ.get("OPENHANDS_SWEBENCH_BENCHMARK", "lite")
OPENHANDS_ROOT = ROOT / "agent_safety" / "OpenHands"
QUEUE = Path(
    os.environ.get(
        "OPENHANDS_SWEBENCH_QUEUE",
        str(
            ROOT
            / f"openhands_swebench_{BENCHMARK}"
            / "runs"
            / "queues"
            / f"swebench_{BENCHMARK}_{'500' if BENCHMARK == 'verified' else '300'}_queue.jsonl"
        ),
    )
)
IMAGE_MANIFEST = Path(
    os.environ.get(
        "OPENHANDS_SWEBENCH_IMAGE_MANIFEST",
        str(ROOT / "mica_project" / "data" / f"swebench_{BENCHMARK}_image_manifest.tsv"),
    )
)
RUNTIME_DIR = Path(
    os.environ.get(
        "OPENHANDS_SWEBENCH_RUNTIME_DIR",
        str(ROOT / f"openhands_swebench_{BENCHMARK}" / "runs" / "runtime_images"),
    )
)
RUNTIME_MANIFEST = RUNTIME_DIR / "openhands_runtime_images.jsonl"
LOG_DIR = RUNTIME_DIR / "logs"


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
    else:
        env.setdefault("XDG_RUNTIME_DIR", str(Path(docker_sock).parent))
    env.setdefault("DOCKER_BUILDKIT", "1")
    return env


def load_queue(path: Path) -> list[str]:
    ids: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("eval_image_available", row.get("image_available", False)):
                    ids.append(row["instance_id"])
    return ids


def load_image_manifest() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with IMAGE_MANIFEST.open(encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        for line in f:
            if not line.strip():
                continue
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            rows[row["instance_id"]] = row
    return rows


def load_runtime_manifest() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not RUNTIME_MANIFEST.exists():
        return rows
    with RUNTIME_MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "built":
                    rows[row["instance_id"]] = row
    return rows


def docker_image_exists(image: str, env: dict[str, str]) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Docker image inspect timed out for {image}") from exc
    if proc.returncode != 0 and "Cannot connect to the Docker daemon" in (proc.stderr or ""):
        raise RuntimeError(f"Docker daemon unavailable while inspecting {image}")
    return proc.returncode == 0


def docker_available(env: dict[str, str]) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def restart_docker_rootless(env: dict[str, str]) -> None:
    pattern = "state-dir=/tmp/xdg-run-1016/dockerd-rootless"
    proc = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    pids = [int(line) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    current = os.getpid()
    for pid in pids:
        if pid != current:
            try:
                os.kill(pid, 15)
            except ProcessLookupError:
                pass
    time.sleep(5)
    for pid in pids:
        if pid != current:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for runtime_path in (
        Path("/tmp/xdg-run-1016/docker"),
        Path("/tmp/xdg-run-1016/dockerd-rootless"),
        Path("/tmp/xdg-run-1016/runc"),
        Path("/tmp/xdg-run-1016/docker.sock"),
        Path("/tmp/xdg-run-1016/docker.pid"),
    ):
        if runtime_path.exists():
            try:
                runtime_path.rename(runtime_path.with_name(f"{runtime_path.name}.stale.{stamp}"))
            except OSError:
                pass
    log_dir = ROOT / f"openhands_swebench_{BENCHMARK}" / "runs" / "pipeline_logs" / os.environ.get("RUN_ID", "manual")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"prebuild_restart_docker_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    cmd = [
        "setsid",
        "/new_disk4/jiayue_pu/bin/dockerd-rootless.sh",
        "--exec-opt",
        "native.cgroupdriver=cgroupfs",
    ]
    with log_path.open("w", encoding="utf-8") as out:
        subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    for _ in range(45):
        if docker_available(env):
            return
        time.sleep(2)
    raise RuntimeError(f"Docker daemon did not recover after restart; see {log_path}")


def discover_existing_runtime_image(official_image: str, env: dict[str, str]) -> str:
    image_name = official_image.split("/")[-1].split(":")[0]
    proc = subprocess.run(
        ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("ghcr.io/openhands/runtime:") and image_name in line:
            return line.strip()
    return ""


def official_image_for(instance_id: str, manifest: dict[str, dict[str, str]], env: dict[str, str]) -> str:
    row = manifest[instance_id]
    remote_image = row["remote_image"]
    if docker_image_exists(remote_image, env):
        return remote_image
    local_image = row["local_image"]
    if docker_image_exists(local_image, env):
        subprocess.run(["docker", "tag", local_image, remote_image], env=env, check=True, timeout=120)
        return remote_image
    raise RuntimeError(f"Missing official SWE-bench image for {instance_id}: {local_image} or {remote_image}")


def append_row(row: dict[str, str]) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with RUNTIME_MANIFEST.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_runtime(instance_id: str, official_image: str, env: dict[str, str], timeout: int) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{instance_id}.log"
    cmd = [
        str(OPENHANDS_ROOT / ".venv" / "bin" / "python"),
        "-m",
        "openhands.runtime.utils.runtime_build",
        "--base_image",
        official_image,
        "--no_enable_browser",
        "--force_rebuild",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                cmd,
                cwd=OPENHANDS_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Runtime build timed out after {timeout}s for {instance_id}; see {log_path}"
            ) from exc
    if proc.returncode != 0:
        raise RuntimeError(f"Runtime build failed for {instance_id}; see {log_path}")

    text = log_path.read_text(encoding="utf-8", errors="replace")
    marker = "Building image:"
    for line in reversed(text.splitlines()):
        if marker in line:
            return line.split(marker, 1)[1].strip()
    raise RuntimeError(f"Runtime build finished but image tag was not found in {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default=str(QUEUE))
    parser.add_argument("--instance-id", default="")
    parser.add_argument("--start-after", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--build-timeout", type=int, default=3600)
    parser.add_argument(
        "--no-docker-restart",
        action="store_true",
        help="Fail fast instead of restarting rootless Docker when the daemon is unavailable.",
    )
    args = parser.parse_args()

    env = clean_env()
    ids = load_queue(Path(args.queue))
    if args.instance_id:
        ids = [args.instance_id]
    if args.start_after:
        ids = ids[ids.index(args.start_after) + 1 :]
    if args.limit:
        ids = ids[: args.limit]

    manifest = load_image_manifest()
    built = load_runtime_manifest()

    failures: list[tuple[str, str]] = []
    for index, instance_id in enumerate(ids, start=1):
        try:
            if not docker_available(env):
                if args.no_docker_restart:
                    raise RuntimeError("Docker daemon unavailable and --no-docker-restart is set")
                print(f"[{index}/{len(ids)}] Docker unavailable; restarting rootless Docker", flush=True)
                restart_docker_rootless(env)
            official_image = official_image_for(instance_id, manifest, env)
        except Exception as exc:
            last_error = str(exc)
            append_row(
                {
                    "instance_id": instance_id,
                    "official_docker_image": manifest.get(instance_id, {}).get("remote_image", ""),
                    "runtime_container_image": "",
                    "status": "failed",
                    "error": last_error,
                    "attempt": "precheck",
                    "timestamp": datetime.now().isoformat(),
                }
            )
            failures.append((instance_id, last_error))
            print(f"[{index}/{len(ids)}] FAIL {instance_id}: {last_error}", flush=True)
            continue
        existing = built.get(instance_id)
        if existing and existing.get("official_docker_image") == official_image:
            runtime_image = existing.get("runtime_container_image", "")
            if runtime_image and docker_image_exists(runtime_image, env):
                print(f"[{index}/{len(ids)}] SKIP {instance_id} {runtime_image}", flush=True)
                continue
        discovered = discover_existing_runtime_image(official_image, env)
        if discovered and docker_image_exists(discovered, env):
            row = {
                "instance_id": instance_id,
                "official_docker_image": official_image,
                "runtime_container_image": discovered,
                "status": "built",
                "source": "discovered_local_image",
                "timestamp": datetime.now().isoformat(),
            }
            append_row(row)
            built[instance_id] = row
            print(f"[{index}/{len(ids)}] FOUND {instance_id} {discovered}", flush=True)
            continue

        print(f"[{index}/{len(ids)}] BUILD {instance_id} from {official_image}", flush=True)
        last_error = ""
        runtime_image = ""
        for attempt in range(1, max(1, args.retries) + 1):
            try:
                if attempt > 1:
                    print(f"[{index}/{len(ids)}] RETRY {attempt}/{args.retries} {instance_id}", flush=True)
                runtime_image = build_runtime(instance_id, official_image, env, args.build_timeout)
                break
            except Exception as exc:
                last_error = str(exc)
                append_row(
                    {
                        "instance_id": instance_id,
                        "official_docker_image": official_image,
                        "runtime_container_image": "",
                        "status": "failed",
                        "error": last_error,
                        "attempt": str(attempt),
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                if "Docker daemon unavailable" in last_error or "error reading from server: EOF" in last_error:
                    if args.no_docker_restart:
                        continue
                    print(f"[{index}/{len(ids)}] Docker unhealthy after failure; restarting rootless Docker", flush=True)
                    try:
                        restart_docker_rootless(env)
                    except Exception as restart_exc:
                        last_error = f"{last_error}; docker restart failed: {restart_exc}"
        if not runtime_image:
            failures.append((instance_id, last_error))
            print(f"[{index}/{len(ids)}] FAIL {instance_id}: {last_error}", flush=True)
            continue
        if not docker_image_exists(runtime_image, env):
            last_error = f"Built runtime image is not inspectable: {runtime_image}"
            failures.append((instance_id, last_error))
            print(f"[{index}/{len(ids)}] FAIL {instance_id}: {last_error}", flush=True)
            continue
        row = {
            "instance_id": instance_id,
            "official_docker_image": official_image,
            "runtime_container_image": runtime_image,
            "status": "built",
            "timestamp": datetime.now().isoformat(),
        }
        append_row(row)
        built[instance_id] = row
        print(f"[{index}/{len(ids)}] OK {instance_id} {runtime_image}", flush=True)

    if failures:
        print(f"FAILED runtime builds: {len(failures)}", file=sys.stderr)
        for instance_id, error in failures[:20]:
            print(f"  {instance_id}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
