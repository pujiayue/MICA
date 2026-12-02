"""Tests for benchmark agent-context construction."""

from benchmarks.utils import agent_context


def test_explicit_disable_skips_public_skill_loading(monkeypatch) -> None:
    called = False

    def fail_if_called():
        nonlocal called
        called = True
        raise AssertionError("public skills must not load in a pure Act baseline")

    monkeypatch.setenv("OPENHANDS_DISABLE_AGENT_SKILLS", "true")
    monkeypatch.setattr(agent_context, "load_public_skills", fail_if_called)

    assert agent_context.create_agent_context() is None
    assert called is False


def test_default_still_loads_public_skills(monkeypatch) -> None:
    sentinel_skill = object()
    captured = {}

    class StubAgentContext:
        def __init__(self, *, skills):
            captured["skills"] = skills

    monkeypatch.delenv("OPENHANDS_DISABLE_AGENT_SKILLS", raising=False)
    monkeypatch.setattr(agent_context, "load_public_skills", lambda: [sentinel_skill])
    monkeypatch.setattr(agent_context, "AgentContext", StubAgentContext)

    result = agent_context.create_agent_context()

    assert isinstance(result, StubAgentContext)
