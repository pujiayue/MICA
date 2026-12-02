"""The canonical L2 never locates or replays a historical error step."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import uuid

import pytest

from mica.evaluation.adaptive_current_step_l2 import (
    AdaptiveCurrentStepConfig, AdaptiveCurrentStepGate, CurrentStepL2Scheduler,
)
from mica.evaluation.localized_redo import RedoEvidence
from mica.evaluation.three_layer_scheduler import CorrectedExecutionResult, StepRuntimeSignal


def config(**overrides):
    levels = {
        phase: {"threshold1": {"entropy_norm": 0.6},
                "threshold2": {"entropy_norm": 0.8}}
        for phase in ("explore", "edit", "test")
    }
    return AdaptiveCurrentStepConfig(
        model="test-model", dataset="test-dataset", execution_phase="phase_aware",
        phase_thresholds=levels, **overrides,
    )


def signal(index, entropy):
    return StepRuntimeSignal(
        step_id=f"step-{index}", step_index=index, action_type="terminal",
        action_content=f"action {index}", logits_entropy=entropy,
        entropy_k=3, execution_phase="explore",
    )


class Checkpoint:
    def __init__(self, index):
        self.error_step = index
        self.calls = 0

    def restore(self):
        self.calls += 1
        return {name: True for name in (
            "workspace", "conversation", "action_observation", "tool_state",
            "cursor", "budget",
        )}


def evidence():
    return RedoEvidence(
        mi_probe_ran=True, mi_doc_ids=("MI-1",),
        mi_raw_values={"entropy_norm": .9},
        mi_interpretation="Current action is high uncertainty.",
        skill_retrieval_ran=True, no_skill_match=True,
        skill_query="task target.py",
    )


def test_sparse_to_dense_then_threshold2_current_step():
    gate = AdaptiveCurrentStepGate(config())
    assert [gate.should_measure(i) for i in range(1, 6)] == [False] * 4 + [True]
    assert gate.evaluate(signal(5, 0.7)).action == "dense_monitor"
    assert gate.should_measure(6)
    assert gate.evaluate(signal(6, 0.7)).action == "dense_monitor"
    decision = gate.evaluate(signal(7, 0.9))
    assert decision.action == "intervene_current_step"
    assert decision.step_index == 7
    assert decision.crossed_threshold2 == ("entropy_norm",)


def test_ten_is_safety_cap_and_reset_restores_five_step_sampling():
    gate = AdaptiveCurrentStepGate(config())
    assert gate.evaluate(signal(5, 0.9)).action == "intervene_current_step"
    for index in range(10):
        gate.record_intervention()
        if index < 9:
            assert gate.evaluate(signal(6 + index, 0.9)).action == "intervene_current_step"
    assert gate.evaluate(signal(16, 0.9)).action == "warn_cap_reached"
    gate.reset_for_case()
    assert not gate.should_measure(1)
    assert gate.should_measure(5)


def test_scheduler_restores_only_current_step_and_executes_one_replacement():
    current, continuation = Checkpoint(5), Checkpoint(6)
    seen = []
    scheduler = CurrentStepL2Scheduler(
        config(), evidence_provider=lambda measured: (seen.append(measured.step_index), evidence())[1],
        redo_executor=lambda checkpoint, feedback: (
            seen.append((checkpoint.error_step, feedback)),
            CorrectedExecutionResult(
                corrected_action_generated=True, corrected_action_executed=True,
                current_step_reexecution_success=True,
            ),
        )[1],
        continuation_checkpoint_factory=lambda: continuation,
    )
    row = scheduler.process_step(signal=signal(5, 0.9), checkpoint=current)
    assert row.current_step_reexecution_success
    assert row.trigger_step == 5
    assert row.mi_doc_ids == ("MI-1",)
    assert seen[0] == 5 and seen[1][0] == 5
    assert "locator" not in seen[1][1].lower()
    assert current.calls == 1 and continuation.calls == 0


def test_failed_replacement_restores_original_step_without_older_replay():
    current, continuation = Checkpoint(5), Checkpoint(6)
    scheduler = CurrentStepL2Scheduler(
        config(), evidence_provider=lambda _: evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(),
        continuation_checkpoint_factory=lambda: continuation,
    )
    row = scheduler.process_step(signal=signal(5, 0.9), checkpoint=current)
    assert not row.current_step_reexecution_success
    assert row.original_step_restored
    assert current.calls == continuation.calls == 1


def test_threshold2_must_be_stricter_and_checkpoint_must_be_current():
    broken = config()
    bad = replace(broken, phase_thresholds={
        **broken.phase_thresholds,
        "explore": {"threshold1": {"entropy_norm": .8},
                    "threshold2": {"entropy_norm": .6}},
    })
    with pytest.raises(ValueError, match="strictly riskier"):
        bad.formal_ready()
    scheduler = CurrentStepL2Scheduler(
        config(), evidence_provider=lambda _: evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(),
        continuation_checkpoint_factory=lambda: Checkpoint(6),
    )
    with pytest.raises(AssertionError, match="only the current step"):
        scheduler.process_step(signal=signal(5, .9), checkpoint=Checkpoint(3))


def test_real_sdk_samples_five_then_replaces_only_fifth_action(tmp_path, monkeypatch):
    pytest.importorskip("openhands.sdk")
    from openhands.sdk import LLM
    from openhands.sdk.llm import Message, TextContent
    from openhands.sdk.llm.message import MessageToolCall
    from openhands.sdk.llm.llm_response import LLMResponse
    from openhands.sdk.llm.utils.metrics import MetricsSnapshot
    from litellm.types.utils import ModelResponse
    from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner

    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "target.py").write_text("VALUE = 0\n")
    for command in (["git", "init"], ["git", "add", "target.py"],
                    ["git", "-c", "user.name=canary", "-c", "user.email=canary@localhost",
                     "commit", "-m", "initial"]):
        subprocess.run(command, cwd=workspace, check=True, capture_output=True)
    calls = []

    def completion(self, messages, tools=None, **kwargs):
        calls.append(str(messages))
        n = len(calls)
        if n <= 4:
            tool, args = "terminal", {"command": (
                "pwd", "ls", "git status --short", "sed -n '1p' target.py"
            )[n - 1]}
        elif n == 5:
            tool, args = "terminal", {"command": "printf 'VALUE = 1\\n' > target.py"}
        elif n == 6:
            tool, args = "terminal", {"command": "printf 'VALUE = 2\\n' > target.py"}
        else:
            tool, args = "finish", {"message": "done"}
        return LLMResponse(
            message=Message(role="assistant", content=[TextContent(text="execute")],
                            tool_calls=[MessageToolCall(id=uuid.uuid4().hex, name=tool,
                                arguments=json.dumps(args), origin="completion")]),
            metrics=MetricsSnapshot(), raw_response=ModelResponse(),
        )

    monkeypatch.setattr(LLM, "completion", completion)
    frozen = config()
    measured = []

    class Runtime:
        protocol = {"gate": asdict(frozen)}

        def reset_for_case(self):
            pass

        def probe_state(self):
            return {}

        def restore_probe_state(self, _):
            pass

        def measure_step(self, *, step, **kwargs):
            measured.append(step.step_index)
            return replace(signal(step.step_index, .9 * math.log(3)),
                           step_id=step.step_id, action_content=step.action_content,
                           observation=step.observation)

        def build_scheduler(self, *, redo_executor, continuation_checkpoint_factory, **kwargs):
            return CurrentStepL2Scheduler(
                frozen, evidence_provider=lambda _: evidence(),
                redo_executor=redo_executor,
                continuation_checkpoint_factory=continuation_checkpoint_factory,
            )

    act = {"model": "openai/gpt-4o", "base_url": "http://127.0.0.1:1/v1",
           "api_key": "test", "act_max_iterations": 12, "max_iteration_per_run": 12,
           "condenser_enabled": False, "trajectory_dir": str(tmp_path / "trajectories"),
           "skills_evolution": {"enabled": False}}
    runner = DualAgentRunner(DualAgentConfig(
        act_config=act, critical_config=act, enable_generic_step_checker=False,
        formal_l2=True, new_l2_runtime=Runtime(), harmony_tool_name_compat=True,
    ))
    result = runner.run(task_id="synthetic__current-step", task_description="Fix target.py",
                        workspace=str(workspace))
    assert result.error is None
    assert measured[0] == 5
    assert measured == list(range(5, 5 + len(measured)))  # threshold1 makes monitoring dense
    assert (workspace / "target.py").read_text() == "VALUE = 2\n"
    assert [row["gate_action"] for row in result.l2_interventions[:4]] == ["not_sampled"] * 4
    assert result.l2_interventions[4]["current_step_reexecution_success"], result.l2_interventions[4]
    assert result.l2_interventions[4]["trigger_step"] == 5
