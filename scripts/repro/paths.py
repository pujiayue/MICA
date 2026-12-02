"""Portable repository and runtime path helpers."""

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_from_repo(value: str | None, default: str) -> Path:
    path = Path(value or default).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


RUNTIME_ROOT = resolve_from_repo(os.getenv("MICA_RUNTIME_ROOT"), "runtime")
DATA_ROOT = resolve_from_repo(os.getenv("MICA_DATA_ROOT"), "runtime/data")
MODEL_ROOT = resolve_from_repo(os.getenv("MICA_MODEL_ROOT"), "runtime/models")
OUTPUT_ROOT = resolve_from_repo(os.getenv("MICA_OUTPUT_ROOT"), "runtime/outputs")
CACHE_ROOT = resolve_from_repo(os.getenv("MICA_CACHE_ROOT"), "runtime/cache")
LOG_ROOT = resolve_from_repo(os.getenv("MICA_LOG_ROOT"), "runtime/logs")


def ensure_runtime_dirs() -> None:
    for path in (RUNTIME_ROOT, DATA_ROOT, MODEL_ROOT, OUTPUT_ROOT, CACHE_ROOT, LOG_ROOT):
        path.mkdir(parents=True, exist_ok=True)
