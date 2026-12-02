#!/usr/bin/env bash
set -euo pipefail

# Emergency rootless Docker whose writable layers live on /dev/sda2.  It is
# intentionally separate from the canonical newdisk1 image store and is used
# only while the /new_disk1 ext4 journal is blocking agent-server startup.
RUNTIME_DIR="/tmp/xdg-run-1016-mica-sda"
DATA_ROOT="/var/tmp/jiayue_pu_mica_docker_sda/docker-data"
EXEC_ROOT="/var/tmp/jiayue_pu_mica_docker_sda/runtime"
CONFIG="/new_disk1/jiayue_pu_data/docker_datasets/daemon.json"
LOG="/var/tmp/jiayue_pu_mica_docker_sda/dockerd-rootless.log"
SOCKET="unix://$RUNTIME_DIR/docker.sock"

export XDG_RUNTIME_DIR="$RUNTIME_DIR"
export PATH="/new_disk4/jiayue_pu/bin:$PATH"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$RUNTIME_DIR" "$DATA_ROOT" "$EXEC_ROOT"
chmod 700 "$RUNTIME_DIR"

if DOCKER_HOST="$SOCKET" timeout 5 docker info >/dev/null 2>&1; then
  printf 'emergency Docker is already ready: %s\n' "$SOCKET"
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
