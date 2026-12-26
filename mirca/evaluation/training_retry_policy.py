"""Fail-closed eligibility rules for supervised locator retries."""

from __future__ import annotations

from typing import Any


def has_structured_infrastructure_failure(row: dict[str, Any]) -> bool:
    """Trust outcome fields, never free-form diagnostic text, for resume routing.

    SWE tasks can legitimately discuss strings such as ``TimeoutError`` or
    ``connection``.  Treating those words in a mechanism explanation as runtime
    evidence incorrectly reopens a semantic failure in the ordinary pass and
    bypasses the required ground-truth-assisted locator retry.
    """
    return bool(
        row.get("final_failure_reason") == "infrastructure"
        or any(
            round_row.get("reflection_reason") == "infrastructure"
            for round_row in row.get("rounds") or []
        )
    )


def should_retry_locator_with_ground_truth(
    *,
    attempted_redo: bool,
    final_success: bool,
    ground_truth_assisted: bool,
    ca_analysis_failed: bool,
    infrastructure_failure: bool,
    stale_validation_protocol: bool,
) -> bool:
    """Only a failed, actually executed ordinary training retry is eligible."""
    return bool(
        attempted_redo and not final_success
        and not ground_truth_assisted
        and not ca_analysis_failed
        and not infrastructure_failure
        and not stale_validation_protocol
    )
