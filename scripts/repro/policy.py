"""Load and enforce the paper data/protocol policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paths import REPO_ROOT


PROTOCOL_PATH = REPO_ROOT / "configs/paper_protocol.json"


def load_protocol() -> dict[str, Any]:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def dataset_config(name: str, *, require_enabled: bool = True) -> dict[str, Any]:
    protocol = load_protocol()
    try:
        config = protocol["datasets"][name]
    except KeyError as exc:
        raise SystemExit(f"dataset is not in the paper allowlist: {name}") from exc
    source = str(config.get("source", ""))
    forbidden = protocol.get("forbidden_sources", [])
    if source in forbidden:
        raise SystemExit(f"forbidden dataset source: {source}")
    if require_enabled and not config.get("enabled", False):
        raise SystemExit(f"dataset is blocked: {name}: {config.get('reason', 'disabled')}")
    return config


def reject_forbidden_text(value: str) -> None:
    for source in load_protocol().get("forbidden_sources", []):
        if source.lower() in value.lower():
            raise SystemExit(f"forbidden dataset source requested: {source}")
