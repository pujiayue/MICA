#!/usr/bin/env python3
"""Relay the pinned, complete Qwen3.6 snapshot from 138 to Yingboyun data1.

Each file is committed only after its SHA-256 and size match the source.  A
restart skips committed files; incomplete .part files are safely overwritten.
The relay streams through this machine without storing model shards locally.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import re
import shlex
import subprocess
import sys
from pathlib import Path

SOURCE_HOST = "gaoling_138_vpn"
DEST_HOST = "yingboyun"
REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"
SOURCE = (
    "/new_disk1/jiayue_pu_data/user_cache/huggingface/hub/"
    "models--Qwen--Qwen3.6-35B-A3B/snapshots/" + REVISION
)
DEST = "/root/data1/models/Qwen3.6-35B-A3B"
NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def remote(host: str, command: str) -> str:
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", host, command], text=True
    ).strip()


def source_manifest() -> list[dict]:
    code = r'''
import hashlib,json,os,pathlib,sys
root=pathlib.Path(sys.argv[1])
out=[]
for path in sorted(root.iterdir()):
    if not path.is_file(): continue
    target=os.path.basename(os.readlink(path)) if path.is_symlink() else ''
    digest=target if len(target)==64 and all(c in '0123456789abcdef' for c in target) else hashlib.sha256(path.read_bytes()).hexdigest()
    out.append({'name':path.name,'size':path.stat().st_size,'sha256':digest})
print(json.dumps(out))
'''
    result = remote(
        SOURCE_HOST,
        "python3 -c " + shlex.quote(code) + " " + shlex.quote(SOURCE),
    )
    files = json.loads(result)
    assert len([f for f in files if f["name"].endswith(".safetensors")]) == 26
    assert all(NAME.fullmatch(f["name"]) and f["size"] > 0 for f in files)
    return files


def verified(name: str, size: int, digest: str) -> bool:
    path = f"{DEST}/{name}"
    result = remote(
        DEST_HOST,
        "if test -f " + shlex.quote(path) + "; then "
        "stat -c '%s' " + shlex.quote(path) + "; else echo 0; fi",
    )
    if int(result) != size:
        return False
    return remote(DEST_HOST, "sha256sum " + shlex.quote(path)).split()[0] == digest


def relay(name: str, size: int, digest: str) -> None:
    src = f"{SOURCE}/{name}"
    part = f"{DEST}/{name}.part"
    source = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", SOURCE_HOST,
         "cat " + shlex.quote(src)],
        stdout=subprocess.PIPE,
    )
    assert source.stdout is not None
    destination = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", DEST_HOST,
         "dd of=" + shlex.quote(part) + " bs=4M status=none"],
        stdin=source.stdout,
    )
    source.stdout.close()
    destination_code = destination.wait()
    source_code = source.wait()
    if source_code or destination_code:
        raise RuntimeError(f"stream failed for {name}: {source_code}, {destination_code}")
    received = remote(DEST_HOST, "stat -c '%s' " + shlex.quote(part))
    actual = remote(DEST_HOST, "sha256sum " + shlex.quote(part)).split()[0]
    if int(received) != size or actual != digest:
        raise RuntimeError(f"checksum/size mismatch for {name}")
    remote(DEST_HOST, "mv -f " + shlex.quote(part) + " " + shlex.quote(f"{DEST}/{name}"))


def direct_group(name: str, patterns: list[str]) -> None:
    arguments = [
        "rsync", "-aL", "--partial", "--inplace", "--append-verify",
        "--info=stats1", "-e", "ssh -p 34374 -o BatchMode=yes",
        *(f"--include={pattern}" for pattern in patterns), "--exclude=*",
        SOURCE + "/", "root@ssh-cn-huabei1.ebcloud.com:" + DEST + "/",
    ]
    command = shlex.join(arguments)
    print(f"starting direct transfer {name}: {', '.join(patterns)}", flush=True)
    result = subprocess.run(
        ["ssh", "-A", "-o", "ClearAllForwardings=yes", SOURCE_HOST, command],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{name} rsync failed: {result.stderr[-1200:]}")
    print(f"finished direct transfer {name}: {result.stdout[-300:].strip()}", flush=True)


def direct_transfer() -> None:
    groups = [
        ("g1", ["model-0000[1-7]-of-00026.safetensors"]),
        ("g2", ["model-0000[8-9]-of-00026.safetensors", "model-0001[0-4]-of-00026.safetensors"]),
        ("g3", ["model-0001[5-9]-of-00026.safetensors", "model-00020-of-00026.safetensors"]),
        ("g4", ["model-0002[1-6]-of-00026.safetensors"]),
        ("metadata", ["*.json", "*.jinja", "*.txt", "*.md", "*.py", "LICENSE", ".gitattributes"]),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda group: direct_group(*group), groups))
    assert len(results) == len(groups)


def direct_repair(name: str) -> None:
    source = f"{SOURCE}/{name}"
    destination = f"root@ssh-cn-huabei1.ebcloud.com:{DEST}/{name}"
    command = shlex.join([
        "rsync", "-aL", "--checksum", "--partial", "--inplace",
        "-e", "ssh -p 34374 -o BatchMode=yes", source, destination,
    ])
    print(f"repairing checksum/size mismatch: {name}", flush=True)
    result = subprocess.run(
        ["ssh", "-A", "-o", "ClearAllForwardings=yes", SOURCE_HOST, command],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"direct repair failed for {name}: {result.stderr[-1200:]}")


def main() -> None:
    mount = remote(DEST_HOST, "findmnt -n -o TARGET -T /root/data1")
    if mount != "/root/data1":
        raise RuntimeError("data1 is not mounted; refusing to write to system disk")
    free = int(remote(DEST_HOST, "df -B1 --output=avail /root/data1 | tail -1"))
    files = source_manifest()
    total = sum(f["size"] for f in files)
    if free < total + 20_000_000_000:
        raise RuntimeError(f"insufficient data1 capacity: free={free}, model={total}")
    remote(DEST_HOST, "mkdir -p " + shlex.quote(DEST))
    print(f"revision={REVISION} files={len(files)} bytes={total}", flush=True)
    if "--direct" in sys.argv[1:]:
        direct_transfer()
    for index, file in enumerate(files, 1):
        name = file["name"]
        if verified(name, file["size"], file["sha256"]):
            print(f"[{index}/{len(files)}] verified {name}", flush=True)
            continue
        print(f"[{index}/{len(files)}] transferring {name} ({file['size']} bytes)", flush=True)
        if "--direct" in sys.argv[1:]:
            direct_repair(name)
            if not verified(name, file["size"], file["sha256"]):
                raise RuntimeError(f"direct repair did not deliver valid {name}")
            print(f"[{index}/{len(files)}] repaired and verified {name}", flush=True)
            continue
        relay(name, file["size"], file["sha256"])
        print(f"[{index}/{len(files)}] committed {name}", flush=True)
    remote(DEST_HOST, "test -f " + shlex.quote(f"{DEST}/model.safetensors.index.json"))
    index = json.loads(remote(DEST_HOST, "cat " + shlex.quote(f"{DEST}/model.safetensors.index.json")))
    expected_shards = {f["name"] for f in files if f["name"].endswith(".safetensors")}
    if set(index["weight_map"].values()) != expected_shards:
        raise RuntimeError("model index does not exactly match the 26 transferred shards")
    legacy = "/root/data/models/Qwen3.6-35B-A3B"
    target = remote(
        DEST_HOST,
        "if test -e " + shlex.quote(legacy) + " || test -L " + shlex.quote(legacy)
        + "; then readlink -f " + shlex.quote(legacy)
        + "; else ln -s " + shlex.quote(DEST) + " " + shlex.quote(legacy)
        + "; readlink -f " + shlex.quote(legacy) + "; fi",
    )
    if target != DEST:
        raise RuntimeError(f"existing legacy model path points elsewhere: {target}")
    remote(
        DEST_HOST,
        "rm -f -- " + shlex.quote(f"{DEST}/model-00001-of-00026.safetensors.part"),
    )
    remote(DEST_HOST, "touch " + shlex.quote(f"{DEST}/.verified_{REVISION}"))
    print(f"COMPLETE revision={REVISION} files={len(files)} bytes={total}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr, flush=True)
        raise
