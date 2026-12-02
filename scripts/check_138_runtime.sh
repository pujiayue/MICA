#!/usr/bin/env bash
set -euo pipefail

SOCKET="${MICA_DATASET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"

echo "GPU status"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo "Model APIs"
for port in 8010 8011 18010 18011; do
  if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${port}/v1/models" >/dev/null; then
    printf 'port %s: ready\n' "$port"
  else
    printf 'port %s: unavailable\n' "$port"
  fi
done

echo "Dataset Docker"
DOCKER_HOST="$SOCKET" timeout 15 docker info \
  --format 'containers={{.Containers}} running={{.ContainersRunning}} images={{.Images}} root={{.DockerRootDir}}'
