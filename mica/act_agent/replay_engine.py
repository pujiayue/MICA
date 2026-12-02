"""Step-level replay engine with sandbox state management and intervention support."""

import io
import re
import subprocess
import tarfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mica.act_agent.act_agent import (
    TaskResult,
    _truncate_observation,
    apply_swe_offline_policy,
)
from mica.act_agent.trajectory_recorder import (
    TrajectoryMeta,
    TrajectoryStep,
    TrajectoryRecorder,
)
from mica.utils.logging import get_logger
from mica.act_agent.workspace_paths import rewrite_workspace_references

logger = get_logger("mica.replay_engine")


def _load_openhands_runtime():
    """Import every OpenHands symbol required by a replay execution.

    Keep this in one place so formal launchers can run the exact same import as
    a preflight.  Import failures are infrastructure failures, not failed agent
    attempts.
    """
    from openhands.sdk import LLM, Agent, Conversation, Tool
    from openhands.sdk.event.llm_convertible import ActionEvent, ObservationEvent
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.terminal import TerminalTool

    return (
        LLM,
        Agent,
        Conversation,
        Tool,
        ActionEvent,
        ObservationEvent,
        FileEditorTool,
        TerminalTool,
    )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SandboxState:
    """Snapshot of the execution context at a given trajectory step.

    Created by StepLevelReplayEngine.replay_until(). Stores everything needed
    to restore the workspace and continue from a specific point:
    - prefix_steps: all steps before the intervention step
    - workspace_snapshot: tarball of workspace files (may be empty)
    - workspace_git_diff: git diff fallback when tarball is unavailable
    """

    trajectory_id: str
    task_id: str
    task_description: str
    benchmark: str
    model: str
    intervention_step_id: str
    prefix_steps: list[TrajectoryStep]
    workspace_snapshot: bytes = field(default_factory=bytes)
    workspace_git_diff: str = ""
    workspace_path: str = ""
    created_at: str = ""

    def has_snapshot(self) -> bool:
        """True if a workspace tarball snapshot is available."""
        return bool(self.workspace_snapshot)


@dataclass
class ReplayResult:
    """Result of a legacy ReplayEngine.replay_with_intervention() call."""

    original_trajectory_id: str
    intervention_step_id: str
    intervention_type: str  # "skip" | "replace"
    new_trajectory_path: str
    success: bool
    total_steps: int
    error: str | None = None


# ---------------------------------------------------------------------------
# StepLevelReplayEngine
# ---------------------------------------------------------------------------


class StepLevelReplayEngine:
    """
    Step-level replay engine with workspace snapshot support.

    Since OpenHands SDK V1 has no built-in replay API, this engine uses the
    context-injection approach:
    1. replay_until()  — load trajectory prefix + optionally snapshot workspace
    2. inject_and_continue() — restore workspace, inject intervention message,
                               run agent from that point onward

    Workspace state is captured as a gzip tarball (excluding .git,
    __pycache__, etc.) so that the agent starts from a consistent filesystem
    state at the intervention point.
    """

    _SNAPSHOT_EXCLUDE = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox"}

    def __init__(self, config: dict[str, Any], trajectory_dir: str = "data/trajectories"):
        self.config = config
        self.trajectory_dir = Path(trajectory_dir)

    @staticmethod
    def validate_runtime() -> None:
        """Fail before a batch starts if the replay SDK cannot be imported."""
        try:
            _load_openhands_runtime()
        except Exception as exc:
            raise RuntimeError(
                "REPLAY_INFRASTRUCTURE: OpenHands replay runtime import failed "
                f"({type(exc).__name__}): {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def replay_until(
        self,
        trajectory_path: str,
        step_id: str,
        workspace: str | None = None,
    ) -> SandboxState:
        """Load trajectory and capture sandbox state just before step_id.

        Args:
            trajectory_path: Path to original trajectory JSONL.
            step_id: The step to intervene at. All earlier steps become prefix.
            workspace: If provided, snapshot the directory as a tarball.

        Returns:
            SandboxState with prefix_steps, snapshot, and metadata.

        Raises:
            FileNotFoundError: trajectory_path does not exist.
            ValueError: step_id not found in trajectory.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)

        inter_idx = None
        for i, step in enumerate(steps):
            if step.step_id == step_id:
                inter_idx = i
                break

        if inter_idx is None:
            available = [s.step_id for s in steps]
            raise ValueError(
                f"step_id '{step_id}' not found in {trajectory_path}. "
                f"Available step_ids: {available}"
            )

        prefix_steps = steps[:inter_idx]

        snapshot = b""
        git_diff = ""
        if workspace:
            ws_path = Path(workspace)
            if ws_path.exists():
                snapshot = self._snapshot_workspace(ws_path)
                git_diff = self._git_diff(str(ws_path))

        return SandboxState(
            trajectory_id=meta.trajectory_id,
            task_id=meta.task_id,
            task_description=meta.task_description,
            benchmark=meta.benchmark,
            model=meta.model or self.config.get("model", ""),
            intervention_step_id=step_id,
            prefix_steps=prefix_steps,
            workspace_snapshot=snapshot,
            workspace_git_diff=git_diff,
            workspace_path=workspace or "",
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def inject_and_continue(
        self,
        state: SandboxState,
        intervention: str,
        output_dir: str | None = None,
        workspace_override: str | None = None,
        skill_step_injector: Any | None = None,
    ) -> TaskResult:
        """Restore workspace state, inject intervention, continue execution.

        Args:
            state: SandboxState from replay_until().
            intervention: Natural-language instruction for the agent
                          (e.g. "skip this step" or "try a different approach").
            output_dir: Directory to write the new trajectory JSONL.
            workspace_override: If provided, use this path as the working
                directory instead of state.workspace_path. Useful when the
                caller has already prepared a fresh git worktree at base_commit
                (so no tarball restore is needed).
            skill_step_injector: Optional step-wise injector with the
                get_checklist_for_action() interface. When provided, retrieved
                principles are prepended to tool observations during replay.

        Returns:
            TaskResult with new trajectory path, success flag, and step count.
        """
        ws_path = workspace_override or state.workspace_path or None
        if not workspace_override and ws_path and state.has_snapshot():
            self._restore_workspace(Path(ws_path), state.workspace_snapshot)
            logger.info(
                "Restored workspace snapshot (%d bytes) to %s",
                len(state.workspace_snapshot), ws_path,
            )

        # Show last 8 steps for recent context; earlier steps are less relevant
        # to the continuation decision and trimming avoids bloating the initial message.
        recent_steps = state.prefix_steps[-8:] if len(state.prefix_steps) > 8 else state.prefix_steps
        prefix_summary = self._format_prefix_summary(recent_steps)
        omitted = len(state.prefix_steps) - len(recent_steps)
        omit_note = f" (showing last {len(recent_steps)} of {len(state.prefix_steps)}; {omitted} earlier steps omitted)" if omitted else ""
        task_description = state.task_description
        if ws_path:
            # Imported trajectories name their old container checkout as
            # /workspace/<repo> and can contain a host Docker-overlay path.
            # A rewind uses a fresh detached worktree; stale paths otherwise
            # make the agent edit the old layer while tests inspect no changes.
            replacement = str(Path(ws_path).resolve())
            task_description = rewrite_workspace_references(task_description, replacement, state.task_id)
            prefix_summary = rewrite_workspace_references(prefix_summary, replacement, state.task_id)
            # Keep archived locator/MI evidence untouched. Only the rendered
            # continuation uses the current checkout, including redo guidance.
            intervention = rewrite_workspace_references(intervention, replacement, state.task_id)
            workspace_directive = (
                "WORKSPACE OVERRIDE (authoritative): the only writable repository "
                f"for this retry is {replacement}. Run every edit, test, and git "
                "command inside this exact directory. Ignore any stale /workspace "
                "or Docker overlay path from the prior trajectory. Put every "
                "scratch/test file inside this repository too; do not create shared "
                "files directly under /tmp, because feedback arms run concurrently.\n\n"
            )
        else:
            workspace_directive = ""
        continuation_msg = (
            f"{workspace_directive}"
            f"Original task: {task_description}\n\n"
            f"Progress so far ({len(state.prefix_steps)} steps completed){omit_note}:\n"
            f"{prefix_summary}\n\n"
            f"Intervention: {intervention}\n\n"
            f"Please continue the task from this point forward."
        )

        out_dir = Path(output_dir) if output_dir else self.trajectory_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        new_trajectory_id = str(uuid.uuid4())
        new_path = out_dir / f"replay_{state.task_id}_{new_trajectory_id[:8]}.jsonl"

        return self._run_injection(
            state=state,
            continuation_msg=continuation_msg,
            trajectory_path=new_path,
            trajectory_id=new_trajectory_id,
            workspace=ws_path,  # may be workspace_override
            skill_step_injector=skill_step_injector,
        )

    # ------------------------------------------------------------------
    # Workspace snapshot / restore
    # ------------------------------------------------------------------

    def _snapshot_workspace(self, workspace: Path) -> bytes:
        """Create an in-memory gzip tarball of the workspace directory.

        Excludes .git, __pycache__, node_modules, and virtual-env dirs.
        Returns empty bytes on error.
        """
        buf = io.BytesIO()
        try:
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                for item in sorted(workspace.rglob("*")):
                    if any(part in self._SNAPSHOT_EXCLUDE for part in item.parts):
                        continue
                    if item.is_file():
                        tar.add(item, arcname=str(item.relative_to(workspace)))
            return buf.getvalue()
        except Exception as e:
            logger.warning("Failed to snapshot workspace %s: %s", workspace, e)
            return b""

    def _restore_workspace(self, workspace: Path, snapshot: bytes) -> None:
        """Extract tarball snapshot into workspace directory.

        Only files in the snapshot are overwritten; other files are untouched.
        """
        if not snapshot:
            return
        workspace.mkdir(parents=True, exist_ok=True)
        try:
            buf = io.BytesIO(snapshot)
            with tarfile.open(fileobj=buf, mode="r:gz") as tar:
                tar.extractall(path=str(workspace), filter="data")
        except Exception as e:
            logger.error("Failed to restore workspace snapshot: %s", e)

    def _git_diff(self, workspace: str) -> str:
        """Return git diff HEAD for the workspace as a text string."""
        try:
            result = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.stdout if result.returncode == 0 else ""
        except Exception:
            return ""

    def _capture_final_patch(self, workspace: str) -> str:
        return self._git_diff(workspace)

    # ------------------------------------------------------------------
    # Internal execution
    # ------------------------------------------------------------------

    def _run_injection(
        self,
        state: SandboxState,
        continuation_msg: str,
        trajectory_path: Path,
        trajectory_id: str,
        workspace: str | None,
        skill_step_injector: Any | None = None,
    ) -> TaskResult:
        """Run context-injected continuation via OpenHands SDK V1."""
        try:
            (
                LLM,
                Agent,
                Conversation,
                Tool,
                ActionEvent,
                ObservationEvent,
                FileEditorTool,
                TerminalTool,
            ) = _load_openhands_runtime()
        except Exception as e:
            logger.exception(
                "OpenHands replay runtime import failed — returning infrastructure failure"
            )
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=trajectory_id,
                trajectory_path=str(trajectory_path),
                success=False,
                total_steps=0,
                error=(
                    "REPLAY_INFRASTRUCTURE: OpenHands replay runtime import failed "
                    f"({type(e).__name__}): {e}"
                ),
            )

        # Rename this child process so `pkill python` from within the workspace
        # does not kill the orchestrator (which was renamed to mica_orchestrator).
        try:
            from setproctitle import setproctitle as _spt
            _spt(f"mica_worker_{state.task_id[:20]}")
        except Exception:
            pass

        recorder = TrajectoryRecorder(trajectory_path)
        recorder.start(
            trajectory_id=trajectory_id,
            task_id=state.task_id,
            task_description=state.task_description,
            benchmark=state.benchmark,
            model=self.config.get("model", ""),
        )

        llm_kwargs: dict = {
            "model": self.config["model"],
            "api_key": self.config.get("api_key", "token-mica"),
            "base_url": self.config.get("base_url"),
            "max_tokens": self.config.get("max_tokens", 4096),
        }
        if "temperature" in self.config:
            llm_kwargs["temperature"] = self.config["temperature"]
        if self.config.get("top_p") is not None:
            llm_kwargs["top_p"] = float(self.config["top_p"])
        if self.config.get("top_k") is not None:
            llm_kwargs["top_k"] = int(self.config["top_k"])
        try:
            from mica.act_agent.tool_name_compat import with_harmony_tool_name_compat
            llm = with_harmony_tool_name_compat(LLM)(**llm_kwargs)
        except Exception as e:
            recorder.finish(success=False, error=f"LLM init failed: {e}")
            logger.exception("LLM init failed for %s", state.task_id)
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=trajectory_id,
                trajectory_path=str(trajectory_path),
                success=False,
                total_steps=0,
                error=f"LLM init failed: {e}",
            )

        # Honor the experiment configuration.  Formal Qwen comparison runs use
        # max_size=240, matching the recorded code_ready protocol instead of the
        # old hard-coded 30-event development threshold.
        condenser = None
        if self.config.get("condenser_enabled", True):
            try:
                from openhands.sdk.context.condenser import LLMSummarizingCondenser
                condenser_llm = LLM(**{**llm_kwargs, "max_tokens": 512, "usage_id": "mica_condenser"})
                condenser = LLMSummarizingCondenser(
                    llm=condenser_llm,
                    max_tokens=30000,
                    max_size=int(self.config.get("condenser_max_size", 30)),
                    keep_first=int(self.config.get("condenser_keep_first", 2)),
                )
            except Exception as _ce:
                logger.warning(
                    "Could not create configured condenser for %s, overflow risk on long tasks: %s",
                    state.task_id, _ce,
                )

        try:
            from openhands.sdk.critic import (
                EmptyPatchCritic,
                IterativeRefinementConfig,
            )

            empty_patch_critic = EmptyPatchCritic(
                iterative_refinement=IterativeRefinementConfig(
                    success_threshold=1.0,
                    max_iterations=int(
                        self.config.get("empty_patch_refinement_max", 3)
                    ),
                )
            )
            agent = Agent(
                llm=llm,
                tools=[
                    Tool(name=TerminalTool.name),
                    Tool(name=FileEditorTool.name),
                ],
                condenser=condenser,
                critic=empty_patch_critic,
            )
            replay_system_prompt = apply_swe_offline_policy(
                agent.static_system_message, state.benchmark
            )
            agent = agent.model_copy(
                update={"system_prompt": replay_system_prompt}
            )
        except Exception as e:
            recorder.finish(success=False, error=f"Agent init failed: {e}")
            logger.exception("Agent init failed for %s", state.task_id)
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=trajectory_id,
                trajectory_path=str(trajectory_path),
                success=False,
                total_steps=0,
                error=f"Agent init failed: {e}",
            )

        cwd = workspace or str(Path.cwd())
        new_steps: list[TrajectoryStep] = []
        step_index = [len(state.prefix_steps)]
        pending: dict[str, TrajectoryStep] = {}
        pending_skill_injection: dict[str, str] = {}
        if skill_step_injector is not None and hasattr(skill_step_injector, "reset_for_task"):
            skill_step_injector.reset_for_task()

        def on_event(event):
            if isinstance(event, ActionEvent):
                step_index[0] += 1
                thought_text = " ".join(t.text for t in (event.thought or []))
                action_content = event.summary or str(event.action) or thought_text[:200]
                step = TrajectoryStep.create(
                    step_index=step_index[0],
                    action_type=event.tool_name or "unknown",
                    action_content=action_content,
                    observation="",
                    raw_llm_output=event.reasoning_content or thought_text,
                    metadata={"event_id": str(event.id), "replayed": True},
                )
                new_steps.append(step)
                recorder.record_step(step)
                pending[str(event.id)] = step
                if skill_step_injector is not None:
                    try:
                        checklist = skill_step_injector.get_checklist_for_action(
                            action_type=step.action_type,
                            action_content=action_content,
                            task_description=state.task_description,
                        )
                    except Exception as exc:
                        logger.debug("step-wise skill retrieval failed: %s", exc)
                        checklist = None
                    if checklist:
                        pending_skill_injection[str(event.id)] = checklist
            elif isinstance(event, ObservationEvent):
                # The regular ActAgent stores a 4K smart-truncated observation
                # in its trajectory, but replay previously left the full tool
                # payload in the live OpenHands conversation.  A single `find`
                # or source-file dump could therefore add ~30K characters and
                # grow a real retry past the model context in four actions.
                # Mutate the event itself so both the agent context and the
                # recorded replay see the same bounded observation.
                raw_observation = getattr(event.observation, "text", "")
                obs_max = int(self.config.get("obs_max_chars", 4000))
                smart = bool(self.config.get("obs_smart_truncate", True))
                obs_text = _truncate_observation(raw_observation, obs_max, smart)
                try:
                    from openhands.sdk.llm import TextContent as _TextContent
                    event.observation.content[:] = [_TextContent(text=obs_text)]
                except Exception as exc:
                    logger.debug("Could not truncate live replay observation: %s", exc)
                matched = pending.pop(str(event.action_id), None)
                checklist = pending_skill_injection.pop(str(event.action_id), None)
                if checklist is not None:
                    try:
                        from openhands.sdk.llm import TextContent as _TextContent
                        note = _TextContent(
                            text=f"{checklist}\n\n--- Tool Result ---\n"
                        )
                        event.observation.content.insert(0, note)
                        logger.info(
                            "Step-wise principle injected into replay observation for %s",
                            state.task_id,
                        )
                    except Exception as exc:
                        logger.warning("Replay step-wise injection failed: %s", exc)
                if matched is not None:
                    matched.observation = obs_text
                    recorder.record_observation(matched.step_id, obs_text)

        try:
            max_iter = self.config.get("max_iteration_per_run", 50)
            conversation = Conversation(
                agent=agent, workspace=cwd, callbacks=[on_event],
                max_iteration_per_run=max_iter,
            )
            conversation.send_message(continuation_msg)
            conversation.run()

            success = self._check_success(conversation)
            final_patch = self._capture_final_patch(cwd)
            recorder.finish(success, final_patch=final_patch)

            return TaskResult(
                task_id=state.task_id,
                trajectory_id=trajectory_id,
                trajectory_path=str(trajectory_path),
                success=success,
                total_steps=len(state.prefix_steps) + len(new_steps),
                final_patch=final_patch,
            )
        except Exception as e:
            # Preserve a valid worktree diff if the SDK raises at its action
            # budget. The SWE-bench test gate, not the exception, judges it.
            final_patch = self._capture_final_patch(cwd)
            error_text = str(e)
            budget_exhausted = (
                "maximum iterations" in error_text.lower()
                or "max iterations" in error_text.lower()
            )
            recorder.finish(
                success=False,
                final_patch=final_patch,
                error=None if budget_exhausted and final_patch.strip() else error_text,
            )
            logger.exception("inject_and_continue failed for %s", state.task_id)
            return TaskResult(
                task_id=state.task_id,
                trajectory_id=trajectory_id,
                trajectory_path=str(trajectory_path),
                success=False,
                total_steps=len(state.prefix_steps) + len(new_steps),
                final_patch=final_patch,
                error=None if budget_exhausted and final_patch.strip() else error_text,
            )

    def _format_prefix_summary(self, steps: list[TrajectoryStep]) -> str:
        """Format completed steps as a concise summary for context injection."""
        if not steps:
            return "(no steps completed yet)"
        lines = []
        for s in steps:
            obs_preview = s.observation[:100].replace("\n", " ") if s.observation else ""
            line = f"  Step {s.step_index} [{s.action_type}]: {s.action_content[:100]}"
            if obs_preview:
                line += f" → {obs_preview}"
            lines.append(line)
        return "\n".join(lines)

    def _check_success(self, conversation) -> bool:
        from openhands.sdk.conversation import ConversationExecutionStatus
        state = getattr(conversation, "state", None)
        if state is None:
            return False
        return state.execution_status == ConversationExecutionStatus.FINISHED


# ---------------------------------------------------------------------------
# ReplayEngine (legacy, kept for backward compatibility)
# ---------------------------------------------------------------------------


class ReplayEngine:
    """
    Legacy context-injection replay engine.

    For new code prefer StepLevelReplayEngine, which adds workspace snapshot
    support and a cleaner two-phase API (replay_until / inject_and_continue).

    Bugs fixed vs. original:
    - intervention_step_id is now correctly stored in ReplayResult
    - ObservationEvent now persists via record_observation() (was in-memory only)
    - ImportError from missing SDK is caught and returned as a failed ReplayResult
    """

    def __init__(self, config: dict[str, Any], trajectory_dir: str = "data/trajectories"):
        self.config = config
        self.trajectory_dir = Path(trajectory_dir)

    def replay_with_intervention(
        self,
        trajectory_path: str,
        intervention_step_id: str,
        intervention_type: str = "skip",
        intervention_instruction: str = "",
        output_dir: str | None = None,
    ) -> ReplayResult:
        """Replay trajectory up to intervention_step_id, apply intervention, continue."""
        meta, steps = TrajectoryRecorder.load(trajectory_path)

        inter_idx = None
        for i, step in enumerate(steps):
            if step.step_id == intervention_step_id:
                inter_idx = i
                break

        if inter_idx is None:
            raise ValueError(
                f"step_id '{intervention_step_id}' not found in {trajectory_path}"
            )

        prefix_steps = steps[:inter_idx]
        logger.info(
            "Replaying %s, intervening at step %d/%d",
            meta.trajectory_id, inter_idx, len(steps),
        )

        return self._execute_replay(
            meta=meta,
            prefix_steps=prefix_steps,
            intervention_step_id=intervention_step_id,
            intervention_type=intervention_type,
            intervention_instruction=intervention_instruction,
            output_dir=output_dir or str(self.trajectory_dir),
        )

    def _execute_replay(
        self,
        meta: TrajectoryMeta,
        prefix_steps: list[TrajectoryStep],
        intervention_step_id: str,
        intervention_type: str,
        intervention_instruction: str,
        output_dir: str,
    ) -> ReplayResult:
        """Execute replay using OpenHands SDK V1 context-injection."""
        try:
            from openhands.sdk import LLM, Agent, Conversation, Tool
            from openhands.sdk.event.llm_convertible import ActionEvent, ObservationEvent
            from openhands.tools.file_editor import FileEditorTool
            from openhands.tools.terminal import TerminalTool
        except ImportError as e:
            logger.warning("OpenHands SDK not available: %s", e)
            new_id = str(uuid.uuid4())
            return ReplayResult(
                original_trajectory_id=meta.trajectory_id,
                intervention_step_id=intervention_step_id,
                intervention_type=intervention_type,
                new_trajectory_path="",
                success=False,
                total_steps=0,
                error=f"OpenHands SDK not available: {e}",
            )

        new_trajectory_id = str(uuid.uuid4())
        new_path = (
            Path(output_dir) / f"replay_{meta.task_id}_{new_trajectory_id[:8]}.jsonl"
        )

        recorder = TrajectoryRecorder(new_path)
        recorder.start(
            trajectory_id=new_trajectory_id,
            task_id=meta.task_id,
            task_description=meta.task_description,
            benchmark=meta.benchmark,
            model=self.config.get("model", ""),
        )

        legacy_llm_kwargs: dict = {
            "model": self.config["model"],
            "api_key": self.config.get("api_key", "token-mica"),
            "base_url": self.config.get("base_url"),
            "max_tokens": self.config.get("max_tokens", 4096),
        }
        if "temperature" in self.config:
            legacy_llm_kwargs["temperature"] = self.config["temperature"]
        if self.config.get("top_p") is not None:
            legacy_llm_kwargs["top_p"] = float(self.config["top_p"])
        if self.config.get("top_k") is not None:
            legacy_llm_kwargs["top_k"] = int(self.config["top_k"])
        llm = LLM(**legacy_llm_kwargs)

        condenser = None
        if self.config.get("condenser_enabled", True):
            try:
                from openhands.sdk.context.condenser import LLMSummarizingCondenser
                condenser_llm = LLM(**{**legacy_llm_kwargs, "max_tokens": 512, "usage_id": "mica_condenser"})
                condenser = LLMSummarizingCondenser(
                    llm=condenser_llm,
                    max_tokens=30000,
                    max_size=int(self.config.get("condenser_max_size", 30)),
                    keep_first=int(self.config.get("condenser_keep_first", 2)),
                )
            except Exception as _ce:
                logger.warning("Could not create configured condenser for legacy replay of %s: %s",
                               meta.task_id, _ce)

        agent = Agent(
            llm=llm,
            tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)],
            condenser=condenser,
        )
        replay_system_prompt = apply_swe_offline_policy(
            agent.static_system_message, meta.benchmark
        )
        agent = agent.model_copy(
            update={"system_prompt": replay_system_prompt}
        )

        prefix_summary = self._format_prefix_summary(prefix_steps)
        if intervention_type == "skip":
            intervention_note = (
                f"Step {len(prefix_steps) + 1} (the one that caused failure) "
                f"should be SKIPPED entirely. Do not repeat it."
            )
        else:
            intervention_note = (
                f"Instead of step {len(prefix_steps) + 1}, do the following: "
                f"{intervention_instruction}"
            )

        continuation_msg = (
            f"Original task: {meta.task_description}\n\n"
            f"The following steps have already been completed:\n{prefix_summary}\n\n"
            f"Intervention: {intervention_note}\n\n"
            f"Please continue the task from this point forward."
        )

        new_steps: list[TrajectoryStep] = []
        step_index = [len(prefix_steps)]
        pending: dict[str, TrajectoryStep] = {}

        def on_event(event):
            if isinstance(event, ActionEvent):
                step_index[0] += 1
                thought_text = " ".join(t.text for t in (event.thought or []))
                action_content = event.summary or str(event.action) or thought_text[:200]
                step = TrajectoryStep.create(
                    step_index=step_index[0],
                    action_type=event.tool_name or "unknown",
                    action_content=action_content,
                    observation="",
                    raw_llm_output=event.reasoning_content or thought_text,
                    metadata={"event_id": str(event.id)},
                )
                new_steps.append(step)
                recorder.record_step(step)
                pending[str(event.id)] = step
            elif isinstance(event, ObservationEvent):
                matched = pending.pop(str(event.action_id), None)
                if matched is not None:
                    obs_text = str(event.observation)[:500]
                    matched.observation = obs_text
                    recorder.record_observation(matched.step_id, obs_text)

        max_iter = self.config.get("max_iteration_per_run", 50)
        conversation = Conversation(
            agent=agent, workspace=str(Path.cwd()), callbacks=[on_event],
            max_iteration_per_run=max_iter,
        )
        conversation.send_message(continuation_msg)
        conversation.run()

        success = self._check_success(conversation)
        recorder.finish(success)

        return ReplayResult(
            original_trajectory_id=meta.trajectory_id,
            intervention_step_id=intervention_step_id,
            intervention_type=intervention_type,
            new_trajectory_path=str(new_path),
            success=success,
            total_steps=len(prefix_steps) + len(new_steps),
        )

    def _format_prefix_summary(self, steps: list[TrajectoryStep]) -> str:
        if not steps:
            return "(no steps completed yet)"
        lines = []
        for s in steps:
            obs_preview = s.observation[:100].replace("\n", " ") if s.observation else ""
            lines.append(
                f"  Step {s.step_index} [{s.action_type}]: {s.action_content[:100]}"
                + (f" → {obs_preview}" if obs_preview else "")
            )
        return "\n".join(lines)

    def _check_success(self, conversation) -> bool:
        from openhands.sdk.conversation import ConversationExecutionStatus
        state = getattr(conversation, "state", None)
        if state is None:
            return False
        return state.execution_status == ConversationExecutionStatus.FINISHED
