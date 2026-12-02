"""
Top-level sitecustomize to ensure our Modal logging patch is always applied.

Python will auto-import ``sitecustomize`` if it is importable on ``sys.path``.
During evaluation ``/workspace/benchmarks`` is on ``PYTHONPATH``, so placing
this file at the repo root guarantees the patch runs before swebench is used.
"""

import os
import sys


print("benchmarks sitecustomize imported", file=sys.stderr, flush=True)

try:
    # Reuse the actual patch logic that lives alongside the benchmarks package.
    from benchmarks.utils.sitecustomize import _apply_modal_logging_patch

    _apply_modal_logging_patch()
except Exception:
    # Avoid breaking startup for non-swebench runs; logging is best-effort.
    pass


def _install_offline_docker_pull_guard() -> None:
    """Block Docker SDK registry fallback during a formal offline run."""
    if os.environ.get("MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE", "0").lower() not in {
        "1",
        "true",
        "yes",
    }:
        return
    try:
        from docker.api.image import ImageApiMixin
        from docker.models.images import ImageCollection

        def blocked_pull(*args, **kwargs):
            raise RuntimeError(
                "MICA_OFFLINE_DOCKER_PULL_BLOCKED: formal experiments use only "
                "exact local images from audited prewarmed daemons"
            )

        ImageCollection.pull = blocked_pull
        ImageApiMixin.pull = blocked_pull
        print(
            "[benchmarks] offline Docker pull guard installed",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(
            f"[benchmarks] failed to install offline Docker pull guard: {exc}",
            file=sys.stderr,
            flush=True,
        )


_install_offline_docker_pull_guard()


def _install_docker_client_timeout() -> None:
    """Raise Docker SDK timeouts for slow fuse-overlayfs container creation."""
    raw_timeout = os.environ.get("MICA_DOCKER_CLIENT_TIMEOUT", "").strip()
    if not raw_timeout:
        return
    try:
        timeout = int(raw_timeout)
        if timeout < 60:
            raise ValueError("timeout must be at least 60 seconds")

        import docker

        original_from_env = docker.from_env

        def from_env_with_timeout(**kwargs):
            kwargs.setdefault("timeout", timeout)
            return original_from_env(**kwargs)

        docker.from_env = from_env_with_timeout
        print(
            f"[benchmarks] Docker SDK timeout set to {timeout}s",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(
            f"[benchmarks] failed to set Docker SDK timeout: {exc}",
            file=sys.stderr,
            flush=True,
        )


_install_docker_client_timeout()
