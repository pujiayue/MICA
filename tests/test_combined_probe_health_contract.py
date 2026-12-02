from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_ca_rewind_loop.py"
SPEC = importlib.util.spec_from_file_location("run_ca_rewind_loop_probe_contract", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _combined() -> dict:
    return {
        "status": "ok",
        "mode": "combined",
        "model_loaded": True,
        "service": "mica-real-mi-hook",
        "evidence": "direct_model_internal",
        "probe": "attention+hidden_state",
        "model": "Qwen3.6-35B-A3B",
    }


def test_combined_endpoint_satisfies_both_direct_probe_contracts() -> None:
    endpoint = "http://127.0.0.1:8011"
    assert MODULE._health_supports_direct_probe(_combined(), "attention", endpoint, endpoint)
    assert MODULE._health_supports_direct_probe(_combined(), "hidden_state", endpoint, endpoint)


def test_combined_endpoint_must_be_the_same_service_url() -> None:
    assert not MODULE._health_supports_direct_probe(
        _combined(),
        "attention",
        "http://127.0.0.1:8011",
        "http://127.0.0.1:8012",
    )


def test_non_internal_or_unknown_service_fails_closed() -> None:
    health = _combined()
    health["evidence"] = "synthetic"
    assert not MODULE._health_supports_direct_probe(health, "attention", "x", "x")
    health = _combined()
    health["service"] = "generic-health"
    assert not MODULE._health_supports_direct_probe(health, "hidden_state", "x", "x")


def test_dedicated_endpoint_remains_supported() -> None:
    health = _combined()
    health.update({"mode": "dedicated", "probe": "attention"})
    assert MODULE._health_supports_direct_probe(health, "attention", "a", "b")
    assert not MODULE._health_supports_direct_probe(health, "hidden_state", "a", "b")
