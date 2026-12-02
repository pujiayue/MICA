#!/usr/bin/env python3
"""Download only paper-approved datasets and record immutable provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from paths import DATA_ROOT, REPO_ROOT, ensure_runtime_dirs
from policy import dataset_config, reject_forbidden_text


SUPPORTED = ("swe_lite", "swe_verified", "gaia")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_ids(config: dict[str, object]) -> set[str]:
    result: set[str] = set()
    for key, value in config.items():
        if key.endswith("_ids") and isinstance(value, str):
            path = REPO_ROOT / value
            result.update(line.strip() for line in path.read_text().splitlines() if line.strip())
    return result


def download(name: str, revision: str | None) -> dict[str, object]:
    config = dataset_config(name)
    source = str(config["source"])
    reject_forbidden_text(source)
    destination = DATA_ROOT / name
    destination.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi

    info = HfApi(token=os.getenv("HF_TOKEN") or None).dataset_info(source, revision=revision)
    resolved_revision = info.sha
    if name == "gaia":
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                repo_id=source,
                repo_type="dataset",
                revision=resolved_revision,
                local_dir=destination / "snapshot",
                token=os.getenv("HF_TOKEN") or None,
            )
        )
        payloads = sorted(p for p in snapshot.rglob("*") if p.is_file())
        output = snapshot
    else:
        from datasets import load_dataset

        dataset = load_dataset(
            source,
            split=str(config["source_split"]),
            revision=resolved_revision,
            token=os.getenv("HF_TOKEN") or None,
        )
        ids = set(str(value) for value in dataset["instance_id"])
        missing = selected_ids(config) - ids
        if missing:
            raise SystemExit(f"{name}: {len(missing)} frozen IDs absent from downloaded revision")
        output = destination / "data.parquet"
        dataset.to_parquet(str(output))
        # The formal SWE runners consume an explicit JSON metadata file.  Keep
        # it under runtime/ so reference patches remain available only to the
        # guarded train-only locator retry and are never committed.
        metadata_output = destination / "tasks.json"
        metadata_output.write_text(
            json.dumps([dict(row) for row in dataset], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        payloads = [output, metadata_output]

    manifest = {
        "schema_version": 1,
        "dataset": name,
        "source": source,
        "requested_revision": revision or "main",
        "resolved_revision": resolved_revision,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "relative_root": str(output.relative_to(REPO_ROOT)),
        "files": [
            {
                "path": str(path.relative_to(REPO_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in payloads
        ],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=(*SUPPORTED, "all"), required=True)
    parser.add_argument("--revision", help="HF commit or tag; resolved commit is always recorded")
    args = parser.parse_args()
    ensure_runtime_dirs()
    names = SUPPORTED if args.dataset == "all" else (args.dataset,)
    print(json.dumps([download(name, args.revision) for name in names], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
