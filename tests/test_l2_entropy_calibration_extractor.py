from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_l2_entropy_calibration_observations.py"
SPEC = importlib.util.spec_from_file_location("extract_l2_entropy", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_extracts_normalized_candidate_entropy() -> None:
    metrics = MODULE.logits_metrics({
        "probe_results": {
            "logits": {
                "logits_entropy": math.log(10) * 0.8,
                "entropy_k": 10,
                "top1_prob": 0.21,
                "_source": "direct_topk_logprobs",
            }
        }
    })
    assert metrics is not None
    assert metrics["entropy_norm"] == pytest.approx(0.8)


@pytest.mark.parametrize("flag", ["_mock", "_approx"])
def test_rejects_non_real_entropy_evidence(flag: str) -> None:
    with pytest.raises(ValueError, match="mock/approx"):
        MODULE.logits_metrics({
            "probe_results": {
                "logits": {
                    "logits_entropy": 1.0,
                    "entropy_k": 10,
                    flag: True,
                }
            }
        })
