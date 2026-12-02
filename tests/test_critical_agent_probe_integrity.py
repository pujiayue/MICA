"""Formal Critical Agent probe evidence must fail closed."""

import pytest

from mica.critical_agent.critical_agent import (
    CriticalAgent,
    _normalize_supervised_candidate_step_id,
)
from mica.probes.base_probe import ProbeResult


class _Registry:
    def __init__(self, result: ProbeResult):
        self.result = result

    def call(self, tool_name, step_id, trajectory_path):
        return self.result


def _execute(result: ProbeResult):
    agent = object.__new__(CriticalAgent)
    agent.probes = _Registry(result)
    return agent._execute_probes("trajectory.jsonl", "step-1", ["probe"])


@pytest.mark.parametrize(
    "result",
    [
        ProbeResult("step-1", "probe", {}, error="hook timeout"),
        ProbeResult("step-1", "probe", {"_mock": True, "value": 0.1}),
        ProbeResult("step-1", "probe", {"_approx": True, "value": 0.1}),
    ],
)
def test_non_direct_probe_evidence_is_rejected(result):
    with pytest.raises(RuntimeError, match="MI_INFRASTRUCTURE"):
        _execute(result)


def test_direct_probe_evidence_is_returned():
    metrics = {"_source": "direct_attention_hook", "value": 0.42}
    assert _execute(ProbeResult("step-1", "probe", metrics)) == {"probe": metrics}


@pytest.mark.parametrize(
    "reported",
    [None, "27", "Step 21", "ROOT_CAUSE_STEP", "target_step_id"],
)
def test_supervised_candidate_format_placeholders_use_known_target(reported):
    target = "74d2a2f4-628a-4464-872c-b9316a5d572b"
    assert _normalize_supervised_candidate_step_id(
        reported, target, {target}
    ) == target


def test_supervised_candidate_preserves_real_alternative_uuid():
    target = "74d2a2f4-628a-4464-872c-b9316a5d572b"
    alternative = "11111111-1111-1111-1111-111111111111"
    assert _normalize_supervised_candidate_step_id(
        alternative, target, {target, alternative}
    ) == alternative


def test_supervised_candidate_strips_step_prefix_from_uuid():
    target = "74d2a2f4-628a-4464-872c-b9316a5d572b"
    assert _normalize_supervised_candidate_step_id(
        f"Step {target}", target, {target}
    ) == target
