"""Preserve raw test output while making arbitrary bytes readable by the grader."""
import hashlib
import json
import os
from pathlib import Path


def readable_test_log(path: Path) -> Path:
    raw = path.read_bytes()
    try:
        raw.decode("utf-8")
        return path
    except UnicodeDecodeError:
        pass
    # Backslash escapes preserve the offending byte values, without dropping
    # lines or editing pytest result markers. The original log is immutable.
    rendered = raw.decode("utf-8", errors="backslashreplace").encode("utf-8")
    target = path.with_name(path.stem + ".utf8" + path.suffix)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(rendered)
    os.replace(temporary, target)
    audit = {
        "raw_path": str(path), "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "grader_path": str(target), "grader_sha256": hashlib.sha256(rendered).hexdigest(),
        "decoding": "utf-8/backslashreplace", "raw_preserved": True,
    }
    metadata = target.with_suffix(target.suffix + ".encoding.json")
    temporary = metadata.with_name(f".{metadata.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(audit, indent=2) + "\n")
    os.replace(temporary, metadata)
    return target
