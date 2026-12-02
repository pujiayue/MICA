from types import SimpleNamespace

from mica.error_locator.multi_candidate_locator import MultiCandidateLocator
from mica.evaluation.training_retry_policy import (
    has_structured_infrastructure_failure,
    should_retry_locator_with_ground_truth,
)


class _FakeCompletions:
    def __init__(self):
        self.messages = None

    def create(self, **kwargs):
        self.messages = kwargs["messages"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=(
                '{"candidate_steps": [{"step_index": 1, "reason": "wrong file", '
                '"error_type_hint": "context_ignorance", "confidence": 0.9}], '
                '"analysis_note": "train supervision"}'
            )
        ))])


def _locator():
    locator = object.__new__(MultiCandidateLocator)
    completions = _FakeCompletions()
    locator._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    locator._model = "fake"
    locator._max_tokens = 100
    locator._is_local = False
    return locator, completions


def test_training_retry_exposes_reference_patch_only_to_locator_prompt():
    locator, completions = _locator()
    meta = SimpleNamespace(trajectory_id="t1", task_description="Fix the bug")
    steps = [SimpleNamespace(
        step_index=1,
        step_id="s1",
        action_type="edit",
        action_content="edit wrong.py",
        observation="tests fail",
    )]
    patch = "diff --git a/right.py b/right.py\n+return fixed"
    result = locator.locate(meta, steps, ground_truth_solution=patch)
    prompt = completions.messages[1]["content"]
    assert patch in prompt
    assert "TRAINING-ONLY GROUND-TRUTH SUPERVISION" in prompt
    assert result.candidates[0].step_id == "s1"


def test_normal_locator_prompt_contains_no_ground_truth_section():
    locator, completions = _locator()
    meta = SimpleNamespace(trajectory_id="t1", task_description="Fix the bug")
    steps = [SimpleNamespace(
        step_index=1, step_id="s1", action_type="read",
        action_content="read code", observation="ok",
    )]
    locator.locate(meta, steps)
    assert "TRAINING-ONLY GROUND-TRUTH SUPERVISION" not in completions.messages[1]["content"]


def test_locator_failure_without_rewind_is_eligible_for_ground_truth_retry():
    assert should_retry_locator_with_ground_truth(
        final_success=False,
        ground_truth_assisted=False,
        ca_analysis_failed=False,
        infrastructure_failure=False,
        stale_validation_protocol=False,
    )


def test_ground_truth_retry_rejects_success_infra_and_consumed_rows():
    base = dict(
        final_success=False,
        ground_truth_assisted=False,
        ca_analysis_failed=False,
        infrastructure_failure=False,
        stale_validation_protocol=False,
    )
    for field in (
        "final_success",
        "ground_truth_assisted",
        "ca_analysis_failed",
        "infrastructure_failure",
        "stale_validation_protocol",
    ):
        values = dict(base)
        values[field] = True
        assert not should_retry_locator_with_ground_truth(**values)


def test_semantic_timeout_words_do_not_reopen_ordinary_training_pass():
    row = {
        "final_failure_reason": "capability",
        "rounds": [
            {
                "reflection_reason": "analysis",
                "reflection_explanation": (
                    "The patch mishandled urllib3 TimeoutError and connection errors."
                ),
            }
        ],
    }
    assert not has_structured_infrastructure_failure(row)


def test_structured_infrastructure_outcome_remains_retryable():
    assert has_structured_infrastructure_failure(
        {
            "final_failure_reason": "capability",
            "rounds": [{"reflection_reason": "infrastructure"}],
        }
    )
