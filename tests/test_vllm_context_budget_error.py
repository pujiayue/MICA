from litellm.exceptions import BadRequestError

from openhands.sdk.llm.exceptions.classifier import is_context_window_exceeded
from openhands.sdk.llm.exceptions.mapping import map_provider_exception
from openhands.sdk.llm.exceptions.types import LLMContextWindowExceedError


def _bad_request(message: str) -> BadRequestError:
    return BadRequestError(
        message=message,
        model="openai/local-vllm",
        llm_provider="openai",
    )


def test_vllm_zero_completion_budget_triggers_condensation() -> None:
    error = _bad_request(
        "max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)"
    )
    assert is_context_window_exceeded(error)
    assert isinstance(map_provider_exception(error), LLMContextWindowExceedError)


def test_other_bad_requests_do_not_trigger_condensation() -> None:
    assert not is_context_window_exceeded(
        _bad_request("max_tokens must be at least 1, got -1")
    )
