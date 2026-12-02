import json
from types import SimpleNamespace
import pytest

from tests.test_three_layer_scheduler import _new_config, _signal, _Checkpoint, _frozen, _evidence
from mica.evaluation.three_layer_scheduler import (
    SequentialMultiMIGate, GateAction, TransactionalL2Scheduler, CorrectedExecutionResult,
    WindowLocalizationRequest, LocatorWindowStep,
)


def test_correlated_probability_signals_are_one_family():
    gate = SequentialMultiMIGate(_new_config(repair_revision="v2", min_steps_before_soft_inspect=0))
    decision = gate.evaluate(_signal(1, top1_prob=.01, top1_top2_margin=.01, entropy_delta=.8))
    assert decision.action == GateAction.WARN
    assert gate.evaluate(_signal(2, top1_prob=.01)).action == GateAction.INSPECT
    assert gate.evaluate(_signal(3, test_failure=True)).shadow_warning


def test_two_actual_families_and_cap_ten():
    gate = SequentialMultiMIGate(_new_config(repair_revision="v2", min_steps_before_soft_inspect=0,
                                          cooldown_steps=0, inspection_cooldown_steps=0,
                                          max_strong_interventions=10))
    for i in range(10):
        assert gate.evaluate(_signal(i+1, top1_prob=.01, goal_alignment=.01)).action == GateAction.INSPECT
        gate.record_strong_intervention()
    assert gate.evaluate(_signal(11, test_failure=True)).shadow_warning
    with pytest.raises(AssertionError):
        gate.record_strong_intervention()


@pytest.mark.parametrize("valid", [False, True])
def test_only_validated_branch_is_accepted(valid):
    clean, continuation = _Checkpoint(1), _Checkpoint(2)
    scheduler = TransactionalL2Scheduler(
        _new_config(repair_revision="v2"), locator_backend="agenttracer",
        locator=lambda r: (_frozen(1) if not r.failure_signals else pytest.fail("MI leaked")),
        evidence_provider=lambda *_: _evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(
            correction_dispatch_success=True, corrected_action_generated=True,
            corrected_action_executed=True, target_path_changed=True,
            patch_nonempty=True, targeted_test_success=valid,
            post_intervention_validation_success=valid),
        localization_recorder=lambda _: None,
        continuation_checkpoint_factory=lambda: continuation)
    record = scheduler.process_step(task_id="train", task_description="task",
                                    signal=_signal(1, test_failure=True), checkpoint=clean)
    assert record.rejected_redo_restored is (not valid)
    assert continuation.calls == int(not valid)
    assert record.post_intervention_validation_success is valid


def test_online_locator_does_not_force_error_or_leak_mi():
    from mica.evaluation.online_locator import OnlineWindowLocator
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k:
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "verdict": "no_localizable_error", "error_step": None, "confidence": .9,
            "reason": "normal exploration"})))]))))
    locator = OnlineWindowLocator({"model": "gpt-oss-20b"}, "agenttracer", client)
    request = WindowLocalizationRequest("train", "fix API", 1, ("entropy", "MI_SECRET"),
        (LocatorWindowStep("s1", 1, "terminal", "cat target.py", "source contents"),))
    assert "MI_SECRET" not in str(locator.messages(request))
    assert locator.locate(request).abstained


def test_sdk_tool_snapshot_roundtrip(tmp_path):
    pytest.importorskip("openhands.sdk")
    from openhands.sdk import Agent, Conversation, LLM, Tool
    from openhands.tools.terminal import TerminalTool
    from openhands.tools.terminal.definition import TerminalAction
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from mica.evaluation.sdk_tool_checkpoint import capture_tools, restore_tools
    def conv():
        return Conversation(agent=Agent(llm=LLM(model="openai/test", api_key="test"),
            tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name),
                   Tool(name=TaskTrackerTool.name)]), workspace=str(tmp_path), persistence_dir=None)
    first, second = conv(), conv()
    try:
        first.execute_tool(TerminalTool.name, TerminalAction(command="export MICA_TEST_MARK=accepted; MICA_LOCAL_MARK=local_value"))
        saved = capture_tools(first)
        assert restore_tools(second, saved)
        result = second.execute_tool(TerminalTool.name, TerminalAction(command='printf "%s %s" "$MICA_TEST_MARK" "$MICA_LOCAL_MARK"'))
        assert "accepted local_value" in result.text
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("validator_passes", [False, True])
def test_real_sdk_transaction_commits_or_reverts_branch(tmp_path, monkeypatch, validator_passes):
    """Real SDK, shell, git and conversation state; deterministic stub model/validator.

    No benchmark numbers or model effectiveness are inferred from this canary.
    """
    from dataclasses import asdict, replace
    from pathlib import Path
    import subprocess
    import uuid
    from openhands.sdk import LLM
    from openhands.sdk.llm import Message, TextContent
    from openhands.sdk.llm.message import MessageToolCall
    from openhands.sdk.llm.llm_response import LLMResponse
    from openhands.sdk.llm.utils.metrics import MetricsSnapshot
    from litellm.types.utils import ModelResponse
    from mica.evaluation.dual_agent_runner import DualAgentRunner, DualAgentConfig
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import run_ca_rewind_loop
    monkeypatch.setattr(run_ca_rewind_loop, "validate_patch_in_instance_image",
                        lambda *a: (validator_passes, "deterministic canary validator", False))
    workspace = tmp_path/"repo"
    workspace.mkdir()
    (workspace/"target.py").write_text("VALUE = 0\n")
    for command in (["git","init"],["git","add","target.py"],
                    ["git","-c","user.name=canary","-c","user.email=canary@localhost","commit","-m","initial"]):
        subprocess.run(command,cwd=workspace,check=True,capture_output=True)
    calls = []
    def completion(self, messages, tools=None, **kwargs):
        calls.append(str(messages))
        # Exercise the real SDK's action=None + AgentErrorEvent sequence too.
        if len(calls) == 1:
            tool, args = "unknown_tool_for_canary", {}
            return LLMResponse(message=Message(role="assistant",content=[],
                tool_calls=[MessageToolCall(id=uuid.uuid4().hex,name=tool,
                    arguments=json.dumps(args),origin="completion")]),
                metrics=MetricsSnapshot(),raw_response=ModelResponse())
        if len(calls) == 2:
            return LLMResponse(message=Message(role="assistant",content=[TextContent(
                text="<|start|>assistant<|channel|>commentary to=functions.terminal<|constrain|>?<|call|>")]),
                metrics=MetricsSnapshot(),raw_response=ModelResponse())
        n = len(calls)-2
        if n == 1:
            tool, args = "terminal<|channel|>analysis", {"command":"printf 'VALUE = 1\\n' > target.py; export MICA_BRANCH=accepted"}
        elif n == 2:
            tool, args = "terminal<|channel|>analysis", {"command":"printf 'VALUE = 2\\n' > target.py; export MICA_BRANCH=REJECTED_BRANCH_SENTINEL"}
        else:
            tool, args = "finish", {"message":"done"}
        return LLMResponse(message=Message(role="assistant",content=[TextContent(text="execute")],
                tool_calls=[MessageToolCall(id=uuid.uuid4().hex, name=tool,
                    arguments=json.dumps(args),origin="completion")]),
                metrics=MetricsSnapshot(),raw_response=ModelResponse())
    monkeypatch.setattr(LLM,"completion",completion)
    cfg = _new_config(repair_revision="v2",redo_action_limit=2,max_strong_interventions=10)
    class Runtime:
        protocol = {"gate":asdict(cfg)}
        def reset_for_case(self): pass
        def probe_state(self): return {}
        def restore_probe_state(self, value): pass
        def measure_step(self, *, step, **kwargs):
            return replace(_signal(step.step_index, test_failure=step.step_index==1),
                           step_id=step.step_id,action_content=step.action_content,
                           observation=step.observation)
        def build_scheduler(self, *, redo_executor, continuation_checkpoint_factory, **kwargs):
            def locator(request):
                first=request.window[0]
                return replace(_frozen(first.step_index),error_step_id=first.step_id)
            return TransactionalL2Scheduler(cfg,locator_backend="agenttracer",locator=locator,
                evidence_provider=lambda *_:_evidence(),redo_executor=redo_executor,
                localization_recorder=lambda _:None,
                continuation_checkpoint_factory=continuation_checkpoint_factory)
    act={"model":"openai/gpt-4o", "base_url":"http://127.0.0.1:1/v1","api_key":"test",
         "act_max_iterations":12,"max_iteration_per_run":12,"condenser_enabled":False,
         "trajectory_dir":str(tmp_path/"trajectories"),"skills_evolution":{"enabled":False}}
    runner=DualAgentRunner(DualAgentConfig(act_config=act,critical_config=act,
        enable_generic_step_checker=False,formal_l2=True,new_l2_runtime=Runtime(),
        harmony_tool_name_compat=True))
    result=runner.run(task_id="synthetic__transaction-1",task_description="Fix target.py",
        workspace=str(workspace), task_fail_to_pass=["test_target"],task_meta={"synthetic":True})
    assert result.error is None
    assert (workspace/"target.py").read_text()==f"VALUE = {2 if validator_passes else 1}\n"
    assert len(result.l2_interventions)>=1
    record=result.l2_interventions[0]
    assert record["post_intervention_validation_success"] is validator_passes
    assert record["rejected_redo_restored"] is (not validator_passes)
    if not validator_passes:
        assert "REJECTED_BRANCH_SENTINEL" not in calls[-1]


def test_missing_evidence_warns_without_aborting_case():
    clean = _Checkpoint(1)
    def unavailable(*args):
        raise RuntimeError("MI_INFRASTRUCTURE: no MI method card matched frozen step")
    scheduler = TransactionalL2Scheduler(
        _new_config(repair_revision="v2"), locator_backend="agenttracer",
        locator=lambda _: _frozen(1), evidence_provider=unavailable,
        redo_executor=lambda *_:pytest.fail("must not redo without evidence"),
        localization_recorder=lambda _:None)
    record=scheduler.process_step(task_id="synthetic",task_description="task",
        signal=_signal(1,test_failure=True),checkpoint=clean)
    assert record.gate_action=="warn" and not record.abort_case
    assert "evidence_unavailable" in record.fail_closed_reason and clean.calls==0


def test_open_vocabulary_error_type_uses_existing_mi_taxonomy_without_relocalizing(monkeypatch):
    from dataclasses import replace
    from mica.mi_doc_library import MIDocLibrary
    from mica.evaluation.new_l2_live_runtime import NewL2LiveRuntime
    library=MIDocLibrary()
    class Observed(Exception): pass
    location=replace(_frozen(1),error_type="InvalidPath")
    # The evidence path now validates that the frozen step exists in the
    # persisted clean trajectory before attempting MI analysis.
    monkeypatch.setattr(
        "mica.evaluation.new_l2_live_runtime.TrajectoryRecorder.load",
        lambda _: (None, [SimpleNamespace(
            step_id=location.error_step_id, step_index=location.error_step)]),
    )
    def analyze(*args,**kwargs):
        assert kwargs["error_type"] != "InvalidPath"
        assert library.select_for_context(kwargs["error_type"],"incorrect tool argument",step_index=1,max_results=2)
        assert kwargs["error_step_index"]==1
        assert kwargs["mi_calibration"]["locator_error_type_original"]=="InvalidPath"
        raise Observed()
    runtime=NewL2LiveRuntime.__new__(NewL2LiveRuntime)
    runtime.critical_agent=SimpleNamespace(_mi_lib=library,analyze_frozen_location=analyze)
    runtime.protocol={"gate":{}}
    with pytest.raises(Observed):
        runtime._evidence(location,None,"synthetic.jsonl")
    assert location.error_type=="InvalidPath" and location.error_step==1


def test_server_header_parser_error_is_not_task_completion():
    from mica.act_agent.tool_name_compat import with_harmony_tool_name_compat
    from openhands.sdk.llm.exceptions import FunctionCallValidationError
    class Base:
        def completion(self,*args,**kwargs):
            raise RuntimeError("unexpected tokens remaining in message header: bad generated header")
    with pytest.raises(FunctionCallValidationError):
        with_harmony_tool_name_compat(Base,reject_fragments=True)().completion([], [])
    with pytest.raises(RuntimeError):
        with_harmony_tool_name_compat(Base)().completion([], [])
