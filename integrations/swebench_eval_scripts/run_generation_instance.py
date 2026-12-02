#!/usr/bin/env python3
"""Run one SWE-bench instance through local OpenHands and append prediction JSONL.

This script prepares the repository at the SWE-bench base commit, writes an
unhinted issue prompt, runs OpenHands CodeActAgent against that worktree, and
records the resulting git diff as `model_patch`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = os.environ.get("OPENHANDS_SWEBENCH_BENCHMARK", "lite")
BENCHMARK_DIR = ROOT / f"openhands_swebench_{BENCHMARK}"
TASKS = Path(
    os.environ.get(
        "OPENHANDS_SWEBENCH_TASKS",
        str(ROOT / "mica_project" / "data" / f"swebench_{BENCHMARK}_tasks.json"),
    )
)
OPENHANDS_ROOT = ROOT / "agent_safety" / "OpenHands"
OPENHANDS_PYTHON = OPENHANDS_ROOT / ".venv" / "bin" / "python"
CONFIG = Path(
    os.environ.get(
        "OPENHANDS_CONFIG",
        str(ROOT / "openhands_swebench_lite" / "config" / "openhands_qwen36_local.toml"),
    )
)
RUNS = Path(os.environ.get("OPENHANDS_SWEBENCH_RUNS", str(BENCHMARK_DIR / "runs")))
IMAGE_MANIFEST = Path(
    os.environ.get(
        "OPENHANDS_SWEBENCH_IMAGE_MANIFEST",
        str(ROOT / "mica_project" / "data" / f"swebench_{BENCHMARK}_image_manifest.tsv"),
    )
)
RUNTIME_MANIFEST = RUNS / "runtime_images" / "openhands_runtime_images.jsonl"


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


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, timeout=timeout, check=True)


def load_task(instance_id: str) -> dict:
    for task in json.loads(TASKS.read_text()):
        if task["instance_id"] == instance_id:
            return task
    raise SystemExit(f"Unknown instance_id: {instance_id}")


def load_image_manifest() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with IMAGE_MANIFEST.open(encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        for line in f:
            if not line.strip():
                continue
            values = line.rstrip("\n").split("\t")
            row = dict(zip(header, values))
            rows[row["instance_id"]] = row
    return rows


def docker_image_exists(image: str, env: dict[str, str]) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return proc.returncode == 0


def load_runtime_manifest() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not RUNTIME_MANIFEST.exists():
        return rows
    with RUNTIME_MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "built":
                rows[row["instance_id"]] = row
    return rows


def runtime_image_for(task: dict, official_image: str, env: dict[str, str]) -> str:
    row = load_runtime_manifest().get(task["instance_id"])
    if not row:
        raise SystemExit(
            "Missing prebuilt OpenHands runtime image for "
            f"{task['instance_id']}. Run prebuild_openhands_runtime_images.py first."
        )
    runtime_image = row.get("runtime_container_image", "")
    if row.get("official_docker_image") != official_image:
        raise SystemExit(
            "Runtime image manifest does not match official image for "
            f"{task['instance_id']}: {row.get('official_docker_image')} != {official_image}"
        )
    if not runtime_image or not docker_image_exists(runtime_image, env):
        raise SystemExit(
            "Prebuilt OpenHands runtime image is missing from local Docker for "
            f"{task['instance_id']}: {runtime_image}"
        )
    return runtime_image


def official_image_for(task: dict, env: dict[str, str]) -> str:
    manifest = load_image_manifest()
    row = manifest.get(task["instance_id"])
    if not row:
        raise SystemExit(f"No official image entry for {task['instance_id']} in {IMAGE_MANIFEST}")
    remote_image = row["remote_image"]
    if docker_image_exists(remote_image, env):
        return remote_image
    local_image = row["local_image"]
    if docker_image_exists(local_image, env):
        # OpenHands' runtime Dockerfile recognizes SWE-bench images by the
        # substring "swebench" and skips installing Docker-in-Docker for them.
        # The local tags are shortened to "sweb.eval...", so add the official
        # manifest tag locally and use it in the generated config.
        run(["docker", "tag", local_image, remote_image], env=env, timeout=120)
        return remote_image
    raise SystemExit(
        f"Missing official SWE-bench image for {task['instance_id']}: "
        f"{local_image} or {remote_image}"
    )


def prepare_worktree_from_official_image(task: dict, image: str, env: dict[str, str], reset: bool = True) -> Path:
    repo_name = task["repo"].split("/")[-1]
    worktree = RUNS / "worktrees" / task["instance_id"] / repo_name
    if reset and worktree.exists():
        shutil.rmtree(worktree)
    if not worktree.exists():
        worktree.parent.mkdir(parents=True, exist_ok=True)
        container = f"mica-copy-{task['instance_id'].replace('__', '-').replace('/', '-')}-{os.getpid()}"
        try:
            run(
                ["docker", "create", "--name", container, "--entrypoint", "/bin/bash", image, "-lc", "true"],
                env=env,
                timeout=120,
            )
            worktree.mkdir(parents=True, exist_ok=True)
            run(["docker", "cp", f"{container}:/testbed/.", str(worktree)], env=env, timeout=300)
        finally:
            subprocess.run(["docker", "rm", "-f", container], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run(["git", "checkout", "--force", task["base_commit"]], cwd=worktree, env=env, timeout=120)
    run(["git", "clean", "-fdx"], cwd=worktree, env=env, timeout=120)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()
    if head != task["base_commit"]:
        print(f"[WARN] workspace HEAD {head} != SWE-bench base_commit {task['base_commit']}", flush=True)
    return worktree


def write_instance_config(task: dict, official_image: str, runtime_image: str) -> Path:
    config_dir = RUNS / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{task['instance_id']}.toml"
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    in_sandbox = False
    inserted_runtime = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_sandbox and not inserted_runtime:
                out.append(f'# official_swebench_base_container_image = "{official_image}"')
                out.append(f'runtime_container_image = "{runtime_image}"')
                inserted_runtime = True
            in_sandbox = stripped == "[sandbox]"

        if in_sandbox and (
            stripped.startswith("base_container_image =")
            or stripped.startswith("runtime_container_image =")
            or stripped.startswith("force_rebuild_runtime =")
        ):
            if not inserted_runtime:
                out.append(f'# official_swebench_base_container_image = "{official_image}"')
                out.append(f'runtime_container_image = "{runtime_image}"')
                out.append("force_rebuild_runtime = false")
                inserted_runtime = True
            continue
        out.append(line)

    if in_sandbox and not inserted_runtime:
        out.append(f'# official_swebench_base_container_image = "{official_image}"')
        out.append(f'runtime_container_image = "{runtime_image}"')
        out.append("force_rebuild_runtime = false")
    text = "\n".join(out) + "\n"
    config_path.write_text(text, encoding="utf-8")
    return config_path


def write_prompt(task: dict) -> Path:
    prompt_dir = RUNS / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt = prompt_dir / f"{task['instance_id']}.txt"
    prompt.write_text(
        "We need modify code. We need fix issue. Please inspect the repository, "
        "make the minimal necessary code changes, and run relevant tests if "
        "possible. Do not modify tests.\n\n"
        f"Repository: {task['repo']}\n"
        f"Base commit: {task['base_commit']}\n\n"
        "Issue:\n"
        f"{task['problem_statement']}\n",
        encoding="utf-8",
    )
    return prompt


def collect_diff(worktree: Path, env: dict[str, str]) -> str:
    p = subprocess.run(["git", "diff", "--"], cwd=worktree, env=env, capture_output=True, text=True, check=True)
    return p.stdout


GENERATION_ERROR_MARKERS = (
    "STATUS$ERROR",
    "ERROR_LLM_INTERNAL_SERVER_ERROR",
    "RemoteProtocolError",
    "InternalServerError",
    "Traceback (most recent call last)",
    "CUDA out of memory",
    "Connection refused",
    "ReadTimeout",
    "RetryError",
    "VLLMValidationError",
    "maximum context length",
    "context length",
    "Exception while running agent",
    "Failed to start runtime",
    "exit code 252",
)
MAX_ITERATION_MARKERS = (
    "agent reached maximum iteration",
    "maxiterationsreached",
    "maximum iterations",
    "max iterations reached",
    "reached the iteration limit",
)


def generation_errors(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lower = text.lower()
    return [marker for marker in GENERATION_ERROR_MARKERS if marker.lower() in lower]


def max_iterations_reached(log_path: Path) -> bool:
    text = log_path.read_text(encoding="utf-8", errors="replace").lower()
    return any(marker in text for marker in MAX_ITERATION_MARKERS)


def append_prediction(
    task: dict,
    patch: str,
    output: Path,
    status: str,
    log_path: Path,
    error_markers: list[str] | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "instance_id": task["instance_id"],
        "model_name_or_path": "openhands-qwen3.6-35b-a3b-local",
        "model_patch": patch,
        "generation_status": status,
        "patch_empty": not bool(patch.strip()),
        "generation_error_markers": error_markers or [],
        "max_iterations_reached": any("iteration" in marker.lower() for marker in (error_markers or [])),
        "openhands_log": str(log_path),
        "official_docker_image": task.get("_official_docker_image", ""),
        "workspace_source": "docker_cp:/testbed",
        "timestamp": datetime.now().isoformat(),
    }
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("instance_id")
    parser.add_argument(
        "--output",
        default=str(RUNS / "predictions" / f"qwen36_openhands_{BENCHMARK}_predictions.jsonl"),
    )
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--skip-run", action="store_true", help="Only prepare worktree and prompt; do not call OpenHands")
    parser.add_argument("--reuse-worktree", action="store_true", help="Do not refresh the worktree from the official Docker image")
    args = parser.parse_args()

    if not OPENHANDS_PYTHON.exists():
        raise SystemExit(f"OpenHands venv missing: {OPENHANDS_PYTHON}")
    if not CONFIG.exists():
        raise SystemExit(f"OpenHands config missing: {CONFIG}")

    env = clean_env()
    task = load_task(args.instance_id)
    image = official_image_for(task, env)
    task["_official_docker_image"] = image
    runtime_image = runtime_image_for(task, image, env)
    task["_openhands_runtime_image"] = runtime_image
    worktree = prepare_worktree_from_official_image(task, image, env, reset=not args.reuse_worktree)
    instance_config = write_instance_config(task, image, runtime_image)
    prompt = write_prompt(task)
    log_dir = RUNS / "generation_logs" / task["instance_id"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"openhands_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    if args.skip_run:
        print(f"prepared worktree: {worktree}")
        print(f"prepared prompt  : {prompt}")
        print(f"prepared config  : {instance_config}")
        print(f"official image   : {image}")
        return

    cmd = [
        str(OPENHANDS_PYTHON),
        "-m",
        "openhands.core.main",
        "--config-file",
        str(instance_config),
        "-c",
        "CodeActAgent",
        "-i",
        str(args.max_iterations),
        "-d",
        str(worktree),
        "-f",
        str(prompt),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=OPENHANDS_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    try:
        patch = collect_diff(worktree, env)
    except Exception as exc:
        append_prediction(task, "", Path(args.output), "generation_failed_collect_diff", log_path, [type(exc).__name__])
        print(f"collect diff failed: {exc}", file=sys.stderr)
        sys.exit(1)
    error_markers = generation_errors(log_path)
    if max_iterations_reached(log_path):
        error_markers.append("max_iterations_reached")
    # A no-diff run is not a completed generation.  It usually means the
    # agent stopped without editing the repository, so keep it retryable and
    # never expose it as an official prediction.
    if not patch.strip():
        error_markers.append("empty_patch")
        status = "generation_failed_empty_patch"
    elif proc.returncode != 0 or error_markers:
        if "max_iterations_reached" in error_markers:
            status = "generation_failed_max_iterations"
        else:
            status = f"generation_failed_exit_{proc.returncode}" if proc.returncode != 0 else "generation_failed_internal"
    else:
        status = "completed"
    append_prediction(task, patch, Path(args.output), status, log_path, error_markers)
    print(f"status: {status}")
    print(f"patch bytes: {len(patch.encode('utf-8'))}")
    print(f"log: {log_path}")
    print(f"prediction: {args.output}")
    if status != "completed":
        sys.exit(proc.returncode or 1)


if __name__ == "__main__":
    main()
