"""GPU-free SDK canary for L2's fifth-action transactional replacement.

Run directly with the production OpenHands Python environment. The LLM and MI
values are deterministic stubs; this tests SDK state restoration, not quality.
"""

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import tempfile
import uuid

from litellm.types.utils import ModelResponse
from openhands.sdk import LLM
from openhands.sdk.llm import Message, TextContent
from openhands.sdk.llm.llm_response import LLMResponse
from openhands.sdk.llm.message import MessageToolCall
from openhands.sdk.llm.utils.metrics import MetricsSnapshot

from mica.evaluation.adaptive_current_step_l2 import (
    AdaptiveCurrentStepConfig,
    CurrentStepL2Scheduler,
)
from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner
from mica.evaluation.localized_redo import RedoEvidence
from mica.evaluation.three_layer_scheduler import StepRuntimeSignal


def main() -> None:
    thresholds = {
        phase: {
            "threshold1": {"entropy_norm": 0.6},
            "threshold2": {"entropy_norm": 0.8},
        }
        for phase in ("explore", "edit", "test")
    }
    gate_config = AdaptiveCurrentStepConfig(
        model="canary", dataset="canary", execution_phase="phase_aware",
        phase_thresholds=thresholds,
    )
    calls = []

    def completion(self, messages, tools=None, **kwargs):
        calls.append(str(messages))
        n = len(calls)
        if n <= 4:
            name, args = "terminal", {
                "command": ("pwd", "ls", "git status --short", "sed -n '1p' target.py")[n - 1]
            }
        elif n == 5:
            name, args = "terminal", {"command": "printf 'VALUE = 1\\n' > target.py"}
        elif n == 6:
            name, args = "terminal", {"command": "printf 'VALUE = 2\\n' > target.py"}
        else:
            name, args = "finish", {"message": "done"}
        return LLMResponse(
            message=Message(
                role="assistant", content=[TextContent(text="execute")],
                tool_calls=[MessageToolCall(
                    id=uuid.uuid4().hex, name=name,
                    arguments=json.dumps(args), origin="completion",
                )],
            ),
            metrics=MetricsSnapshot(), raw_response=ModelResponse(),
        )

    LLM.completion = completion

    class Runtime:
        protocol = {"gate": asdict(gate_config)}

        def reset_for_case(self):
            pass

        def probe_state(self):
            return {}

        def restore_probe_state(self, value):
            pass

        def measure_step(self, *, step, **kwargs):
            return StepRuntimeSignal(
                step_id=step.step_id, step_index=step.step_index,
                action_type="terminal", action_content=step.action_content,
                observation=step.observation,
                logits_entropy=(0.9 if step.step_index == 5 else 0.1) * math.log(3),
                entropy_k=3,
                execution_phase="explore",
            )

        def build_scheduler(self, *, redo_executor, continuation_checkpoint_factory, **kwargs):
            def evidence(_):
                return RedoEvidence(
                    mi_probe_ran=True, mi_doc_ids=("MI-1",),
                    mi_raw_values={"entropy_norm": 0.9},
                    mi_interpretation="uncertain", skill_retrieval_ran=True,
                    no_skill_match=True, skill_query="target.py",
                )

            return CurrentStepL2Scheduler(
                gate_config, evidence_provider=evidence,
                redo_executor=redo_executor,
                continuation_checkpoint_factory=continuation_checkpoint_factory,
            )

    with tempfile.TemporaryDirectory(prefix="mica-l2-sdk-canary-") as directory:
        workspace = Path(directory)
        (workspace / "target.py").write_text("VALUE = 0\n")
        for command in (
            ["git", "init"], ["git", "add", "target.py"],
            ["git", "-c", "user.name=canary", "-c", "user.email=canary@localhost",
             "commit", "-m", "initial"],
        ):
            subprocess.run(command, cwd=workspace, check=True, capture_output=True)
        act = {
            "model": "openai/gpt-4o", "base_url": "http://127.0.0.1:1/v1",
            "api_key": "test", "act_max_iterations": 12,
            "max_iteration_per_run": 12, "condenser_enabled": False,
            "trajectory_dir": str(workspace / "trajectories"),
            "skills_evolution": {"enabled": False},
        }
        runner = DualAgentRunner(DualAgentConfig(
            act_config=act, critical_config=act,
            enable_generic_step_checker=False, formal_l2=True,
            new_l2_runtime=Runtime(), harmony_tool_name_compat=True,
        ))
        result = runner.run(
            task_id="synthetic__current-step", task_description="Fix target.py",
            workspace=str(workspace),
        )
        intervention = [
            row for row in result.l2_interventions
            if row.get("gate_action") == "intervene_current_step"
        ]
        content = (workspace / "target.py").read_text()
        print({
            "error": result.error,
            "content": content.strip(),
            "interventions": intervention,
        })
        assert result.error is None, result.error
        assert content == "VALUE = 2\n", content
        assert len(intervention) == 1, intervention
        assert intervention[0]["trigger_step"] == 5
        assert intervention[0]["current_step_reexecution_success"] is True


if __name__ == "__main__":
    main()
