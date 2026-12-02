#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="/tmp/xdg-run-1016-swegym"
DATA_ROOT="/new_disk1/jiayue_pu_data/docker_swegym_validation/docker-data"
EXEC_ROOT="/new_disk1/jiayue_pu_data/docker_swegym_validation/runtime"
CONFIG="/new_disk1/jiayue_pu_data/docker_swegym_validation/daemon.json"
LOG="/new_disk1/jiayue_pu_data/docker_swegym_validation/dockerd-rootless.log"
SOCKET="unix://$RUNTIME_DIR/docker.sock"

export XDG_RUNTIME_DIR="$RUNTIME_DIR"
export PATH="/new_disk4/jiayue_pu/bin:$PATH"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
mkdir -p "$RUNTIME_DIR" "$DATA_ROOT" "$EXEC_ROOT" "$(dirname "$CONFIG")"
chmod 700 "$RUNTIME_DIR"

if [[ ! -s "$CONFIG" ]]; then
  cp /new_disk1/jiayue_pu_data/docker_datasets/daemon.json "$CONFIG"
fi
if DOCKER_HOST="$SOCKET" timeout 5 docker info >/dev/null 2>&1; then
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
