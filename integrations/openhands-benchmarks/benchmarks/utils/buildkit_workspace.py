"""OpenHands workspace backed by a long-running BuildKit RUN step.

This is an infrastructure fallback for hosts whose Docker daemon can build images
but cannot create containers through the Docker containers API.  The agent server
still runs in the exact prebuilt evaluation image; only the launch transport differs.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import httpx
from pydantic import Field, PrivateAttr

from openhands.sdk.workspace import RemoteWorkspace


_IP_RE = re.compile(r"BUILDKIT_RUNTIME_IPS=([^\r\n]+)")


class BuildKitWorkspace(RemoteWorkspace):
    """Run the agent server in an uncached BuildKit step and connect remotely."""

    host: str = "http://127.0.0.1:1"
    server_image: str
    forward_env: list[str] = Field(default_factory=list)
    health_check_timeout: float = 300.0

    _build_process: subprocess.Popen[str] | None = PrivateAttr(default=None)
    _log_thread: threading.Thread | None = PrivateAttr(default=None)
    _log_path: Path | None = PrivateAttr(default=None)
    _recent_logs: deque[str] = PrivateAttr(default_factory=lambda: deque(maxlen=160))
    _candidate_ips: list[str] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any) -> None:
        port_text = os.environ.get("OPENHANDS_BUILDKIT_PORT")
        if not port_text:
            raise RuntimeError("OPENHANDS_BUILDKIT_PORT must be set per evaluation worker")
        port = int(port_text)
        dockerfile = os.environ.get("OPENHANDS_BUILDKIT_DOCKERFILE")
        if not dockerfile or not Path(dockerfile).is_file():
            raise RuntimeError("Set OPENHANDS_BUILDKIT_DOCKERFILE to a local Dockerfile")
        context_dir = os.environ.get(
            "OPENHANDS_BUILDKIT_CONTEXT", str(Path(dockerfile).resolve().parent)
        )
        log_dir = Path(
            os.environ.get(
                "OPENHANDS_BUILDKIT_LOG_DIR", "/tmp/openhands-buildkit-workspaces"
            )
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = log_dir / f"buildkit-{port}-{uuid.uuid4().hex}.log"

        command = [
            "docker",
            "build",
            "--network",
            "host",
            "--progress",
            "plain",
            "--no-cache",
            "--build-arg",
            f"BASE_IMAGE={self.server_image}",
            "--build-arg",
            f"AGENT_SERVER_PORT={port}",
            "--file",
            dockerfile,
            context_dir,
        ]
        self._build_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._log_thread = threading.Thread(target=self._drain_logs, daemon=True)
        self._log_thread.start()

        deadline = time.monotonic() + self.health_check_timeout
        last_error = "agent-server address has not appeared in BuildKit output"
        while time.monotonic() < deadline:
            process = self._build_process
            if process is None or process.poll() is not None:
                tail = "".join(self._recent_logs)
                self.cleanup()
                raise RuntimeError(
                    "BuildKit agent-server process exited during startup.\n" + tail
                )
            for ip in list(self._candidate_ips):
                url = f"http://{ip}:{port}"
                try:
                    response = httpx.get(f"{url}/health", timeout=2.0)
                    if response.is_success:
                        object.__setattr__(self, "host", url)
                        object.__setattr__(self, "api_key", None)
                        super().model_post_init(context)
                        return
                    last_error = f"health returned HTTP {response.status_code} at {url}"
                except Exception as exc:
                    last_error = f"{type(exc).__name__} at {url}: {exc}"
            time.sleep(0.5)

        tail = "".join(self._recent_logs)
        self.cleanup()
        raise RuntimeError(
            f"BuildKit agent-server health timeout ({last_error}).\n{tail}"
        )

    def _drain_logs(self) -> None:
        process = self._build_process
        log_path = self._log_path
        if process is None or process.stdout is None or log_path is None:
            return
        with log_path.open("a", encoding="utf-8") as log_file:
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()
                self._recent_logs.append(line)
                match = _IP_RE.search(line)
                if match:
                    for value in match.group(1).split():
                        ip = value.strip().rstrip("/")
                        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", ip):
                            if ip not in self._candidate_ips:
                                self._candidate_ips.append(ip)

    def cleanup(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        process = self._build_process
        self._build_process = None
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
        thread = self._log_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3)
        self._log_thread = None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.cleanup()

