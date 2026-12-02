#!/usr/bin/env python3
"""Recover a gzip-compressed docker-archive polluted by skopeo progress text.

The damaged stream is accepted only when every skipped gap between valid tar
headers consists entirely of printable text. Payload bytes are copied exactly.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path
from typing import BinaryIO

BLOCK = 512
ZERO_BLOCK = b"\0" * BLOCK


def tar_header_valid(header: bytes) -> bool:
    if len(header) != BLOCK or header[257:262] != b"ustar":
        return False
    raw = header[148:156].rstrip(b"\0 ")
    try:
        stored = int(raw or b"0", 8)
    except ValueError:
        return False
    calculated = sum(header[:148]) + 8 * 32 + sum(header[156:])
    return calculated == stored


def tar_size(header: bytes) -> int:
    raw = header[124:136]
    if raw[0] & 0x80:
        return int.from_bytes(raw, "big", signed=True)
    return int(raw.rstrip(b"\0 ") or b"0", 8)


def safe_gap(gap: bytes) -> bool:
    return bool(gap) and all(
        byte == 0 or byte in (9, 10, 13) or 32 <= byte <= 126 for byte in gap
    )


def read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise EOFError(f"unexpected EOF with {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def copy_exact(stream: BinaryIO, output: BinaryIO | None, size: int) -> None:
    remaining = size
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise EOFError(f"unexpected EOF with {remaining} bytes remaining")
        if output is not None:
            output.write(chunk)
        remaining -= len(chunk)


def next_header(stream: BinaryIO) -> tuple[bytes, bytes, bool]:
    window = read_exact(stream, BLOCK)
    gap = bytearray()
    while True:
        if tar_header_valid(window):
            return window, bytes(gap), False
        if window == ZERO_BLOCK:
            second = read_exact(stream, BLOCK)
            if second == ZERO_BLOCK:
                return ZERO_BLOCK + ZERO_BLOCK, bytes(gap), True
            window = window[1:] + second[:1]
            gap.append(0)
            continue
        gap.append(window[0])
        byte = stream.read(1)
        if not byte:
            raise EOFError("no next valid tar header before EOF")
        window = window[1:] + byte


def recover(source: Path, destination: Path | None) -> None:
    entries = 0
    gaps = 0
    skipped = 0
    output_context = gzip.open(destination, "wb", compresslevel=1) if destination else None
    try:
        with gzip.open(source, "rb") as stream:
            while True:
                header, gap, at_end = next_header(stream)
                if gap:
                    if not safe_gap(gap):
                        preview = gap[:80].hex()
                        raise ValueError(
                            f"unsafe non-text gap before entry {entries + 1}: "
                            f"length={len(gap)} preview_hex={preview}"
                        )
                    gaps += 1
                    skipped += len(gap)
                    preview_text = (
                        gap[:120]
                        .replace(b"\0", b"<NUL>")
                        .decode("ascii", "replace")
                        .replace("\n", "\\n")
                    )
                    print(
                        f"gap={gaps} before_entry={entries + 1} bytes={len(gap)} "
                        f"text={preview_text!r}",
                        flush=True,
                    )
                if at_end:
                    if output_context is not None:
                        output_context.write(header)
                    break

                entries += 1
                if output_context is not None:
                    output_context.write(header)
                size = tar_size(header)
                padded = ((size + BLOCK - 1) // BLOCK) * BLOCK
                copy_exact(stream, output_context, padded)
    finally:
        if output_context is not None:
            output_context.close()

    print(
        f"OK entries={entries} text_gaps={gaps} skipped_bytes={skipped} "
        f"output={destination or '-'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    recover(args.source, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
