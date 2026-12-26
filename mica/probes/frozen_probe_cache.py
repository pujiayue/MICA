"""Immutable cache for direct model-internal MI probe observations.

Large checkpoints may need all available GPUs for one model replica.  In that
layout attention and hidden-state probes are collected in audited, sequential
passes before the Act service starts.  This module validates and serves those
observations by the content hash of the original trajectory and its frozen
locator step; it never falls back to a different step or trajectory.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_EXPECTED_SOURCES = {
    "get_attention_to_goal": "direct_attention_hook",
    "get_hidden_state_norm": "direct_hidden_state_hook",
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_identity(value: str) -> str:
    path = Path(value)
    return str(path.resolve()) if path.is_absolute() else value


@lru_cache(maxsize=8)
def _load_cache(cache_dir_raw: str) -> tuple[dict[str, Any], dict[tuple[str, str, str], dict]]:
    cache_dir = Path(cache_dir_raw).resolve()
    manifest_path = cache_dir / "manifest.json"
    results_path = cache_dir / "results.jsonl"
    if not manifest_path.is_file() or not results_path.is_file():
        raise RuntimeError(f"frozen MI cache is incomplete: {cache_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("frozen") is not True:
        raise RuntimeError(f"frozen MI cache manifest is not immutable: {manifest_path}")
    observed_hash = file_sha256(results_path)
    if observed_hash != manifest.get("results_sha256"):
        raise RuntimeError(
            f"frozen MI cache results hash mismatch: expected={manifest.get('results_sha256')} "
            f"observed={observed_hash}"
        )
    records: dict[tuple[str, str, str], dict] = {}
    for line_number, line in enumerate(results_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        probe = str(row.get("probe_type") or "")
        step_id = str(row.get("step_id") or "")
        trajectory_sha = str(row.get("trajectory_sha256") or "")
        source = (row.get("metrics") or {}).get("_source")
        if source != _EXPECTED_SOURCES.get(probe):
            raise RuntimeError(
                f"frozen MI cache row {line_number} is not direct evidence: "
                f"probe={probe!r} source={source!r}"
            )
        key = (probe, step_id, trajectory_sha)
        if not all(key) or key in records:
            raise RuntimeError(f"invalid/duplicate frozen MI cache key at row {line_number}: {key}")
        records[key] = row
    if int(manifest.get("record_count") or -1) != len(records):
        raise RuntimeError("frozen MI cache record count does not match manifest")
    return manifest, records


def validate_frozen_probe_cache(
    cache_dir: str | Path,
    *,
    model_name: str,
    required_probes: tuple[str, ...] = tuple(_EXPECTED_SOURCES),
) -> dict[str, Any]:
    manifest, records = _load_cache(str(Path(cache_dir).resolve()))
    if _model_identity(str(manifest.get("model") or "")) != _model_identity(model_name):
        raise RuntimeError(
            f"frozen MI cache model mismatch: expected={_model_identity(model_name)!r} "
            f"observed={manifest.get('model')!r}"
        )
    present = {key[0] for key in records}
    missing = sorted(set(required_probes) - present)
    if missing:
        raise RuntimeError(f"frozen MI cache lacks required direct probes: {missing}")
    return manifest


def cached_probe_metrics(
    cache_dir: str | Path,
    *,
    model_name: str,
    probe_type: str,
    step_id: str,
    trajectory_path: str | Path,
) -> dict[str, Any]:
    """Return an exact cached observation or fail closed.

    The trajectory content hash prevents a same-named case, rewritten history,
    or locator-step mismatch from silently reusing unrelated MI evidence.
    """
    manifest, records = _load_cache(str(Path(cache_dir).resolve()))
    if _model_identity(str(manifest.get("model") or "")) != _model_identity(model_name):
        raise RuntimeError("frozen MI cache model identity changed")
    trajectory_sha = file_sha256(trajectory_path)
    key = (probe_type, str(step_id), trajectory_sha)
    row = records.get(key)
    if row is None:
        raise RuntimeError(
            "frozen MI cache miss for immutable locator step: "
            f"probe={probe_type} step={step_id} trajectory_sha256={trajectory_sha}"
        )
    metrics = json.loads(json.dumps(row["metrics"]))
    metrics["_frozen_cache_results_sha256"] = manifest["results_sha256"]
    metrics["_frozen_cache_trajectory_sha256"] = trajectory_sha
    return metrics
