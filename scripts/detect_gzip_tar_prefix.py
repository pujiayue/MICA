#!/usr/bin/env python3
"""Print the decompressed byte offset of the first valid tar header."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    with gzip.open(path, "rb") as stream:
        data = stream.read(1024 * 1024)

    for offset in range(max(0, len(data) - 511)):
        header = data[offset : offset + 512]
        if len(header) != 512 or header[257:262] != b"ustar":
            continue
        raw_checksum = header[148:156].rstrip(b"\0 ")
        try:
            stored = int(raw_checksum or b"0", 8)
        except ValueError:
            continue
        calculated = sum(header[:148]) + 8 * 32 + sum(header[156:])
        if calculated == stored:
            print(offset)
            return

    raise SystemExit(f"no valid tar header found in first MiB: {path}")


if __name__ == "__main__":
    main()
