#!/usr/bin/env python3
"""Resume and verify the pinned full Qwen3.6-35B-A3B snapshot on data1.

The source SHA-256 manifest is generated from the already-complete 138 HF
snapshot.  A marker is written only after every file and the weight index pass.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote

DEST = Path("/root/data1/models/Qwen3.6-35B-A3B")
MANIFEST = Path(__file__).with_name("qwen36_35b_a3b_995ad96_manifest.json")
LEGACY = Path("/root/data/models/Qwen3.6-35B-A3B")
BASE_URL = "https://hf-mirror.com/Qwen/Qwen3.6-35B-A3B/resolve"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and sha256(path) == entry["sha256"]


def download(entry: dict, revision: str) -> None:
    name = entry["name"]
    if name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"unsafe model filename: {name!r}")
    path = DEST / name
    if valid(path, entry):
        print(f"verified existing {name}", flush=True)
        return
    for attempt in range(2):
        if path.exists() and path.stat().st_size >= entry["size"]:
            bad = path.with_name(f"{name}.corrupt.{int(time.time())}.{attempt}")
            path.replace(bad)
            print(f"preserved invalid file as {bad.name}", flush=True)
        url = f"{BASE_URL}/{revision}/{quote(name)}"
        print(f"downloading {name} from byte {path.stat().st_size if path.exists() else 0}", flush=True)
        command = [
            "curl", "--silent", "--show-error", "--location", "--fail",
            "--continue-at", "-", "--retry", "6", "--retry-delay", "3",
            "--connect-timeout", "15", "--speed-time", "120", "--speed-limit", "4096",
            "--output", str(path), url,
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        if result.returncode == 0 and valid(path, entry):
            print(f"verified downloaded {name} ({entry['size']} bytes)", flush=True)
            return
        print(f"retrying {name}: curl={result.returncode} {result.stderr[-300:]}", flush=True)
        if path.exists():
            bad = path.with_name(f"{name}.corrupt.{int(time.time())}.{attempt}")
            path.replace(bad)
    raise RuntimeError(f"failed to download and verify {name}")


def main() -> None:
    mounted = subprocess.check_output(
        ["findmnt", "-n", "-o", "TARGET", "-T", "/root/data1"], text=True
    ).strip()
    if mounted != "/root/data1":
        raise RuntimeError("data1 is not mounted: refusing to write to system disk")
    manifest = json.loads(MANIFEST.read_text())
    revision = manifest["revision"]
    if revision != "995ad96eacd98c81ed38be0c5b274b04031597b0":
        raise RuntimeError("unexpected model revision")
    entries = manifest["files"]
    if len(entries) != 40 or sum(x["name"].endswith(".safetensors") for x in entries) != 26:
        raise RuntimeError("expected all 26 model shards and 14 supporting files")
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / ".download.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        marker = DEST / f".verified_{revision}"
        if marker.is_file():
            return
        free = shutil.disk_usage(DEST).free
        if free < 100_000_000_000:
            raise RuntimeError(f"data1 has only {free} free bytes")
        print(f"revision={revision} files={len(entries)} expected_bytes={sum(x['size'] for x in entries)}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(download, entry, revision): entry["name"] for entry in entries}
            for future in as_completed(futures):
                future.result()
        index = json.loads((DEST / "model.safetensors.index.json").read_text())
        expected_shards = {x["name"] for x in entries if x["name"].endswith(".safetensors")}
        if set(index["weight_map"].values()) != expected_shards:
            raise RuntimeError("model index does not exactly match 26 verified shards")
        if LEGACY.is_symlink():
            if LEGACY.resolve() != DEST:
                raise RuntimeError(f"legacy model link points elsewhere: {LEGACY.resolve()}")
        elif LEGACY.exists():
            raise RuntimeError(f"legacy model path already exists: {LEGACY}")
        else:
            LEGACY.symlink_to(DEST)
        part = DEST / "model-00001-of-00026.safetensors.part"
        if part.is_file():
            part.unlink()
        marker.touch()
        print(f"COMPLETE revision={revision} all 40 files SHA-256 verified", flush=True)


if __name__ == "__main__":
    main()
