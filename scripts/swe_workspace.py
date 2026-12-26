"""SWE workspace helpers for one explicitly selected Docker daemon."""
import os
from pathlib import Path
import subprocess

def route_existing_official_image(image):
    os.environ.setdefault("DOCKER_HOST", os.getenv("MIRCA_DOCKER_HOST", "unix:///var/run/docker.sock"))
    return "configured_docker", {}

RUNTIME_PREFIX = os.environ.get("MIRCA_RUNTIME_TAG_PREFIX", "43376f1-7645fe5")
AGENT_OCI_RECORD_ROOT = Path(
    os.environ.get("MIRCA_AGENT_OCI_RECORD_ROOT", "")
) if os.environ.get("MIRCA_AGENT_OCI_RECORD_ROOT") else None
AGENT_IMAGE = os.environ.get(
    "OPENHANDS_EVAL_AGENT_SERVER_IMAGE", "ghcr.io/openhands/eval-agent-server"
)
def agent_image(instance_id: str) -> str:
    if AGENT_OCI_RECORD_ROOT is not None:
        record = AGENT_OCI_RECORD_ROOT / f"{instance_id}.digest"
        if not record.is_file():
            raise RuntimeError(f"missing audited agent OCI record: {record}")
        fields = record.read_text(encoding="utf-8").split()
        if len(fields) < 2 or not fields[1].startswith(
            "ghcr.io/openhands/eval-agent-server:"
        ):
            raise RuntimeError(f"invalid audited agent OCI record: {record}")
        return fields[1]
    repo, name = instance_id.split("__", 1)
    custom = f"sweb.eval.x86_64.{repo}_1776_{name}".lower()
    return f"{AGENT_IMAGE}:{RUNTIME_PREFIX}-{custom}-source-minimal"


def image_exists(image: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=30, check=False,
    )
    return result.returncode == 0


def capture_patch_against_base(worktree: str, base_commit: str) -> str:
    """Capture the disposable worktree against the immutable task base commit."""
    if not worktree or not base_commit:
        return ""
    staged = subprocess.run(
        ["git", "add", "-A"], cwd=worktree, capture_output=True, text=True,
        timeout=60, check=False,
    )
    if staged.returncode != 0:
        return ""
    diff = subprocess.run(
        ["git", "diff", "--cached", "--binary", base_commit, "--"],
        cwd=worktree, capture_output=True, text=True, timeout=60, check=False,
    )
    return diff.stdout if diff.returncode == 0 else ""


