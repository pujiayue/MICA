"""Read the precommitted instruction text separately from case and evaluation data."""

import hashlib
import json
import os
from pathlib import Path


def read_cards(stages, expected_hash=None):
    path = os.environ.get("MIRCA_VEP_CARD_INSTRUCTIONS")
    if not path:
        raise ValueError("Set MIRCA_VEP_CARD_INSTRUCTIONS to a private, frozen template file")
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_hash is not None and expected_hash != digest:
        raise ValueError("L3 instruction registry changed")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != set(stages):
        raise ValueError("expected an instruction for each L3 mechanism")
    for value in obj.values():
        parts = value.split("; ", 2) if isinstance(value, str) else []
        if len(parts) != 3 or not all(
            part.startswith(prefix) and part[len(prefix) :].strip()
            for part, prefix in zip(parts, ("WHEN ", "DO ", "CHECK "))
        ):
            raise ValueError("expected WHEN / DO / CHECK instructions")
    return {name: obj[name] for name in stages}, digest
