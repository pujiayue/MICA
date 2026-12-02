#!/usr/bin/env bash
set -euo pipefail

# Run this on a machine that can access Docker Hub.
# It pulls official SWE-bench Lite remote images, saves each as tar.gz, and
# removes the image afterward by default to save local disk.

MANIFEST="${1:-data/swebench_lite_image_manifest.tsv}"
OUTDIR="${2:-swebench_lite_image_tars}"
KEEP_LOCAL="${KEEP_LOCAL:-0}"

mkdir -p "$OUTDIR"

tail -n +2 "$MANIFEST" | while IFS=$'\t' read -r instance_id remote_image local_image tar_name; do
  [ -n "$remote_image" ] || continue
  out="$OUTDIR/$tar_name"
  if [ -s "$out" ]; then
    echo "[skip] $instance_id already saved: $out"
    continue
  fi

  echo "[pull] $remote_image"
  docker pull --platform linux/amd64 "$remote_image"

  echo "[save] $out"
  docker save "$remote_image" | gzip -1 > "$out"

  if [ "$KEEP_LOCAL" != "1" ]; then
    docker rmi "$remote_image" >/dev/null 2>&1 || true
  fi
done

echo "Done. Transfer this directory to the server, e.g.:"
echo "  rsync -avP $OUTDIR/ USER@SERVER:/new_disk1/jiayue_pu_data/code_ready/swebench_lite_image_tars/"
