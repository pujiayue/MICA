from types import SimpleNamespace

from mica.evaluation.workspace_checkpoint import (
    AgentRuntimeSnapshot,
    FullTransactionalCheckpoint,
)


class _Events(list):
    pass


class _Conversation:
    def __init__(self):
        self.state = SimpleNamespace(
            events=_Events(["user", "action-1", "observation-1"]),
            agent_state={"plan": "inspect"},
        )


class _Event:
    def __init__(self, event_id, tool_call_id):
        self.id = event_id
        self.tool_call_id = tool_call_id


class _Workspace:
    def __init__(self):
        self.calls = 0

    def restore(self):
        self.calls += 1


class _Adapter:
    def __init__(self, result, preflight=None):
        self.result = result
        self.preflight = preflight or {
            "conversation": True, "action_observation": True,
            "tool_state": True, "cursor": True, "budget": True,
        }
        self.snapshots = []

    def preflight_restore(self, snapshot):
        return self.preflight

    def restore_conversation(self, snapshot):
        self.snapshots.append(snapshot)
        return self.result


def test_full_checkpoint_requires_all_runtime_components():
    snapshot = AgentRuntimeSnapshot.capture(
        conversation=_Conversation(),
        action_observation_history=({"step": 1},),
        tool_state={"terminal": {"cwd": "/repo"}},
        execution_cursor=2,
        remaining_step_budget=498,
        remaining_token_budget=4000,
    )
    workspace = _Workspace()
    adapter = _Adapter({
        "conversation": True, "action_observation": True,
        "tool_state": True, "cursor": True, "budget": True,
    })
    checkpoint = FullTransactionalCheckpoint(
        error_step=2, workspace_checkpoint=workspace,
        runtime_snapshot=snapshot, conversation_adapter=adapter,
    )
    result = checkpoint.restore()
    assert result == {
        "workspace": True, "conversation": True,
        "action_observation": True, "tool_state": True,
        "cursor": True, "budget": True,
    }
    assert workspace.calls == 1
    assert adapter.snapshots[0].execution_cursor == 2
    assert adapter.snapshots[0].remaining_step_budget == 498


def test_full_checkpoint_does_not_optimistically_fill_missing_components():
    snapshot = AgentRuntimeSnapshot.capture(
        conversation=_Conversation(), action_observation_history=(),
        tool_state={}, execution_cursor=1, remaining_step_budget=499,
        remaining_token_budget=None,
    )
    checkpoint = FullTransactionalCheckpoint(
        error_step=1, workspace_checkpoint=_Workspace(),
        runtime_snapshot=snapshot,
        conversation_adapter=_Adapter({"conversation": True}),
    )
    result = checkpoint.restore()
    assert result["workspace"]
    assert result["conversation"]
    assert not result["tool_state"]
    assert not result["budget"]


def test_full_checkpoint_does_not_touch_workspace_when_runtime_is_not_ready():
    snapshot = AgentRuntimeSnapshot.capture(
        conversation=_Conversation(), action_observation_history=(),
        tool_state={}, execution_cursor=1, remaining_step_budget=499,
        remaining_token_budget=None,
    )
    workspace = _Workspace()
    checkpoint = FullTransactionalCheckpoint(
        error_step=1, workspace_checkpoint=workspace,
        runtime_snapshot=snapshot,
        conversation_adapter=_Adapter({}, preflight={"conversation": False}),
    )
    result = checkpoint.restore()
    assert not any(result.values())
    assert workspace.calls == 0


def test_clean_snapshot_rejects_an_already_persisted_offending_action():
    conversation = _Conversation()
    conversation.state.events = [_Event("action-id", "tool-call-id")]
    try:
        AgentRuntimeSnapshot.capture(
            conversation=conversation, action_observation_history=(), tool_state={},
            execution_cursor=2, remaining_step_budget=498,
            remaining_token_budget=None,
            offending_event_ids=("tool-call-id",),
        )
    except AssertionError as exc:
        assert "already present in clean snapshot" in str(exc)
    else:
        raise AssertionError("offending action must not remain in clean history")
