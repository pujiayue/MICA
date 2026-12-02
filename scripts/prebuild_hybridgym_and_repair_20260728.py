#!/usr/bin/env python3
"""Repair known SWE runtimes and prebuild HybridGym runtimes on the new disk.

All builds use the dataset Docker rooted on /new_disk1. Known repaired SWE
runtime images are then copied back to the old-disk Docker without deleting
any existing tag or layer.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "official_benchmarks/sources/openhands-benchmarks"
PYTHON = BENCH / ".venv/bin/python"
NEW_SOCKET = "unix:///tmp/xdg-run-1016-datasets/docker.sock"
OLD_SOCKET = "unix:///tmp/xdg-run-1016/docker.sock"
ARTIFACT_ROOT = Path(
    "/new_disk1/jiayue_pu_data/qwen36_full_baseline_queue_20260728/prebuild"
)
LOG_PATH = ARTIFACT_ROOT / "hybridgym_and_swe_repair.log"
MANIFEST_PATH = ARTIFACT_ROOT / "hybridgym_and_swe_repair.json"
REPAIR_IDS = ["pytest-dev__pytest-5495", "pytest-dev__pytest-5692"]
HYBRID_SPECS = [
    ("hybridgym-depsearch", "43376f1-hybridgym-depsearch-binary"),
    ("hybridgym-funcgen", "43376f1-hybridgym-funcgen-binary"),
    ("hybridgym-funclocalize", "43376f1-hybridgym-funclocalize-binary"),
    ("hybridgym-issuelocalize", "43376f1-hybridgym-issuelocalize-binary"),
]


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as target:
        target.write(line + "\n")


def docker_env(socket: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DOCKER_HOST"] = socket
    env["XDG_RUNTIME_DIR"] = str(Path(socket.removeprefix("unix://")).parent)
    env["NO_PROXY"] = "localhost,127.0.0.1,183.174.228.138"
    env["OPENHANDS_SUPPRESS_BANNER"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["DOCKER_BUILDKIT"] = "1"
    for key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        env.pop(key, None)
    return env


def run(
    command: list[str],
    *,
    socket: str = NEW_SOCKET,
    timeout: int = 7200,
) -> subprocess.CompletedProcess[str]:
    log("RUN " + " ".join(command))
    result = subprocess.run(
        command,
        cwd=BENCH,
        env=docker_env(socket),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    with LOG_PATH.open("a", encoding="utf-8") as target:
        target.write(result.stdout)
        if result.stdout and not result.stdout.endswith("\n"):
            target.write("\n")
    log(f"DONE rc={result.returncode}")
    return result


def image_exists(image: str, socket: str = NEW_SOCKET) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        env=docker_env(socket),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    return result.returncode == 0


def validate_image(image: str, socket: str = NEW_SOCKET) -> bool:
    result = run(
        ["docker", "run", "--rm", "--entrypoint", "/bin/true", image],
        socket=socket,
        timeout=600,
    )
    return result.returncode == 0


def matching_runtime_tags(instance_id: str) -> list[str]:
    suffix = instance_id.split("__", 1)[1]
    result = run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        timeout=300,
    )
    return sorted(
        {
            line.strip()
            for line in result.stdout.splitlines()
            if line.startswith("ghcr.io/openhands/eval-agent-server:")
            and suffix in line
            and line.strip() != "ghcr.io/openhands/eval-agent-server:<none>"
        }
    )


def copy_tags_to_old(tags: list[str]) -> bool:
    if not tags:
        return False
    log(f"COPY_TO_OLD tags={len(tags)} primary={tags[0]}")
    save = subprocess.Popen(
        ["docker", "save", *tags],
        env=docker_env(NEW_SOCKET),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert save.stdout is not None
    load = subprocess.run(
        ["docker", "load"],
        env=docker_env(OLD_SOCKET),
        stdin=save.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=3600,
        check=False,
    )
    save.stdout.close()
    save_stderr = save.stderr.read().decode(errors="replace") if save.stderr else ""
    save_rc = save.wait(timeout=300)
    with LOG_PATH.open("a", encoding="utf-8") as target:
        target.write(load.stdout)
        target.write(save_stderr)
    log(f"COPY_TO_OLD_DONE save_rc={save_rc} load_rc={load.returncode}")
    return save_rc == 0 and load.returncode == 0


def main() -> int:
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "started_at": now(),
        "new_docker": NEW_SOCKET,
        "old_docker": OLD_SOCKET,
        "swe_repair": {},
        "hybridgym": {},
    }

    select_path = ARTIFACT_ROOT / "repair_swe_runtime_ids.txt"
    select_path.write_text("\n".join(REPAIR_IDS) + "\n", encoding="utf-8")
    swe_build = run(
        [
            str(PYTHON),
            "-m",
            "benchmarks.swebench.build_images",
            "--dataset",
            "princeton-nlp/SWE-bench_Lite",
            "--split",
            "test",
            "--image",
            "ghcr.io/openhands/eval-agent-server",
            "--target",
            "source-minimal",
            "--max-workers",
            "1",
            "--max-retries",
            "1",
            "--select",
            str(select_path),
            "--force-build",
        ],
        timeout=14400,
    )
    results["swe_build_returncode"] = swe_build.returncode

    for instance_id in REPAIR_IDS:
        tags = matching_runtime_tags(instance_id)
        valid_new = bool(tags) and validate_image(tags[0], NEW_SOCKET)
        copied = valid_new and copy_tags_to_old(tags)
        valid_old = copied and validate_image(tags[0], OLD_SOCKET)
        results["swe_repair"][instance_id] = {
            "tags": tags,
            "valid_new": valid_new,
            "copied_to_old": copied,
            "valid_old": valid_old,
        }

    sys.path.insert(0, str(BENCH))
    from benchmarks.utils.build_utils import ensure_local_image
    from benchmarks.utils.constants import EVAL_AGENT_SERVER_IMAGE

    for key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        os.environ.pop(key, None)
    os.environ.update(docker_env(NEW_SOCKET))

    for custom_tag, tag_suffix in HYBRID_SPECS:
        expected = f"{EVAL_AGENT_SERVER_IMAGE}:{tag_suffix}"
        entry: dict[str, object] = {"expected_image": expected}
        try:
            built = ensure_local_image(
                agent_server_image=expected,
                base_image="python:3.11-bookworm",
                custom_tag=custom_tag,
                target="binary",
            )
            entry["built"] = built
            entry["exists"] = image_exists(expected, NEW_SOCKET)
            entry["valid"] = bool(entry["exists"]) and validate_image(
                expected, NEW_SOCKET
            )
        except Exception as exc:
            entry["error"] = repr(exc)
            entry["valid"] = False
            log(f"HYBRID_FAILED tag={custom_tag} error={exc!r}")
        results["hybridgym"][custom_tag] = entry
        MANIFEST_PATH.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    results["finished_at"] = now()
    MANIFEST_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    failed = [
        name
        for name, row in results["hybridgym"].items()
        if not row.get("valid")
    ]
    failed += [
        name
        for name, row in results["swe_repair"].items()
        if not row.get("valid_new")
    ]
    log(f"COMPLETE failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
