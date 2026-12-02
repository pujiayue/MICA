#!/usr/bin/env bash
set -euo pipefail

# Rootless Docker used by all current MICA generation/evaluation workers.
# Keep the explicit cgroupfs option: on this host it makes rootless Docker
# correctly fall back to cgroup=none.  Without it Docker selects an unavailable
# user systemd slice and agent-server containers accept TCP connections but
# never serve /health.
RUNTIME_DIR="/tmp/xdg-run-1016-datasets"
DATA_ROOT="/new_disk1/jiayue_pu_data/docker_datasets/docker-data"
EXEC_ROOT="/new_disk1/jiayue_pu_data/docker_datasets/runtime"
CONFIG="/new_disk1/jiayue_pu_data/docker_datasets/daemon.json"
LOG="/new_disk1/jiayue_pu_data/docker_datasets/dockerd-rootless.log"
SOCKET="unix://$RUNTIME_DIR/docker.sock"
COMPAT_RUN_DIR="/new_disk1/jiayue_pu_data/docker_datasets/run"

export XDG_RUNTIME_DIR="$RUNTIME_DIR"
export PATH="/new_disk4/jiayue_pu/bin:$PATH"
# The host's optional localhost proxy is not reachable from RootlessKit's
# network namespace.  Inheriting it makes every registry pull fail with
# proxyconnect 127.0.0.1:17890.  The configured registry mirrors are directly
# reachable, so the daemon must not inherit host proxy variables.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$RUNTIME_DIR" "$EXEC_ROOT"
chmod 700 "$RUNTIME_DIR"
mkdir -p "$COMPAT_RUN_DIR"

# Keep a stable data-disk path for monitoring scripts and long-lived workers.
# The rootless runtime itself must stay under /tmp because unix socket paths
# inside newdisk1 were observed to become stale after daemon recovery.
ln -sfn "$RUNTIME_DIR/docker.sock" "$COMPAT_RUN_DIR/docker.sock"

if DOCKER_HOST="$SOCKET" timeout 5s docker info >/dev/null 2>&1; then
  printf 'dataset Docker is already ready: %s\n' "$SOCKET"
  exit 0
fi

exec /new_disk4/jiayue_pu/bin/dockerd-rootless.sh \
  --config-file="$CONFIG" \
  --data-root="$DATA_ROOT" \
  --exec-root="$EXEC_ROOT" \
  --pidfile="$RUNTIME_DIR/docker.pid" \
  --host="$SOCKET" \
  --exec-opt native.cgroupdriver=cgroupfs \
  >>"$LOG" 2>&1
