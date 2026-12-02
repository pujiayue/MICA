#!/usr/bin/env bash
set -euo pipefail

# Run this on the server after uploading tar.gz files.
# It loads all tar.gz images and retags official remote names to local
# no-namespace names expected by harness runs with `--namespace none`.

MANIFEST="${1:-data/swebench_lite_image_manifest.tsv}"
INDIR="${2:-/new_disk1/jiayue_pu_data/code_ready/swebench_lite_image_tars}"

if [ ! -f "$MANIFEST" ]; then
  echo "Missing manifest: $MANIFEST" >&2
  exit 1
fi

if [ ! -d "$INDIR" ]; then
  echo "Missing image tar directory: $INDIR" >&2
  exit 1
fi

tail -n +2 "$MANIFEST" | while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
  [ -n "$remote_image" ] || continue
  tar_path="$INDIR/$tar_name"

  if docker image inspect "$local_image" >/dev/null 2>&1; then
    echo "[ok] local exists $local_image"
    continue
  fi

  if ! docker image inspect "$remote_image" >/dev/null 2>&1; then
    if [ -s "$tar_path" ]; then
      echo "[load] $tar_path"
      docker load -i "$tar_path"
    else
      echo "[missing tar] $instance_id $tar_path" >&2
      continue
    fi
  fi

  if docker image inspect "$remote_image" >/dev/null 2>&1; then
    echo "[tag] $remote_image -> $local_image"
    docker tag "$remote_image" "$local_image"
  elif docker image inspect "$local_image" >/dev/null 2>&1; then
    echo "[ok] loaded as local $local_image"
  else
    echo "[missing image after load] $instance_id" >&2
  fi
done

echo "Final check:"
python3 scripts/check_swebench_lite_images.py --manifest "$MANIFEST"
