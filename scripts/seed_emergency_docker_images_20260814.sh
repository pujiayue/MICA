#!/usr/bin/env bash
set -euo pipefail

SOURCE="${SOURCE_DOCKER_HOST:-unix:///tmp/xdg-run-1016-datasets/docker.sock}"
TARGET="${TARGET_DOCKER_HOST:-unix:///tmp/xdg-run-1016-mica-sda/docker.sock}"
LIST="${1:?text file containing one exact image reference per line}"

while IFS= read -r image; do
  [[ -n "$image" && "$image" != \#* ]] || continue
  if DOCKER_HOST="$TARGET" docker image inspect "$image" >/dev/null 2>&1; then
    printf '[present] %s\n' "$image"
    continue
  fi
  if ! DOCKER_HOST="$SOURCE" docker image inspect "$image" >/dev/null 2>&1; then
    printf '[missing-source] %s\n' "$image" >&2
    continue
  fi
  printf '[transfer] %s\n' "$image"
  DOCKER_HOST="$SOURCE" docker image save "$image" \
    | DOCKER_HOST="$TARGET" docker image load
done < "$LIST"
