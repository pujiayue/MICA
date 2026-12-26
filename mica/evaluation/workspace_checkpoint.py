"""Exact per-step workspace checkpoints for formal-L2 online correction."""

from __future__ import annotations

import os
import shutil
import subprocess
import copy
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


logger = logging.getLogger(__name__)


def copy_event_for_checkpoint(event: Any) -> Any:
    """Detach SDK events without copying live tool executors and their locks."""
    if hasattr(event, "model_dump") and hasattr(type(event), "model_validate"):
        return type(event).model_validate(event.model_dump(mode="json"))
    return copy.deepcopy(event)


def _git(root: Path, *args: str, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        input=input_bytes,
        capture_output=True,
        check=False,
    )


def _untracked(root: Path) -> set[str]:
    result = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return {
        value.decode(errors="surrogateescape")
        for value in result.stdout.split(b"\0") if value
    }


def _safe_path(root: Path, relative: str) -> Path:
    target = (root / relative).resolve(strict=False)
    base = root.resolve()
    if target != base and base not in target.parents:
        raise RuntimeError(f"workspace checkpoint path escapes repository: {relative}")
    return target


@dataclass(frozen=True)
class UntrackedEntry:
    kind: str
    payload: bytes


@dataclass(frozen=True)
class GitWorkspaceCheckpoint:
    root: Path
    head_sha: str
    tracked_patch: bytes
    untracked: dict[str, UntrackedEntry]

    @classmethod
    def capture(cls, workspace: str | Path) -> "GitWorkspaceCheckpoint":
        root = Path(workspace).resolve()
        inside = _git(root, "rev-parse", "--is-inside-work-tree")
        if inside.returncode or inside.stdout.strip() != b"true":
            raise RuntimeError(f"formal L2 requires an isolated git workspace: {root}")
        head = _git(root, "rev-parse", "HEAD")
        if head.returncode:
            raise RuntimeError(head.stderr.decode(errors="replace"))
        diff = _git(root, "diff", "--binary", "--full-index", "HEAD", "--", ".")
        if diff.returncode:
            raise RuntimeError(diff.stderr.decode(errors="replace"))
        entries: dict[str, UntrackedEntry] = {}
        for relative in sorted(_untracked(root)):
            path = _safe_path(root, relative)
            if path.is_symlink():
                entries[relative] = UntrackedEntry("symlink", os.readlink(path).encode())
            elif path.is_file():
                entries[relative] = UntrackedEntry("file", path.read_bytes())
        return cls(
            root=root,
            head_sha=head.stdout.decode().strip(),
            tracked_patch=diff.stdout,
            untracked=entries,
        )

    def restore(self) -> None:
        current_untracked = _untracked(self.root)
        reset = _git(self.root, "reset", "--hard", self.head_sha)
        if reset.returncode:
            raise RuntimeError(reset.stderr.decode(errors="replace"))

        # Remove only paths created after this exact checkpoint. Never invoke
        # a broad git-clean operation on the workspace.
        # Re-scan after reset so a bad step's `git add` cannot hide a newly
        # created path from the pre-reset untracked inventory.
        current_untracked.update(_untracked(self.root))
        for relative in sorted(current_untracked - set(self.untracked), reverse=True):
            path = _safe_path(self.root, relative)
            if path.is_symlink() or path.is_file():
                path.unlink(missing_ok=True)
            elif path.is_dir():
                shutil.rmtree(path)

        if self.tracked_patch:
            applied = _git(
                self.root, "apply", "--binary", "--whitespace=nowarn", "-",
                input_bytes=self.tracked_patch,
            )
            if applied.returncode:
                raise RuntimeError(applied.stderr.decode(errors="replace"))

        for relative, entry in self.untracked.items():
            path = _safe_path(self.root, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink() or path.is_file():
                path.unlink()
            if entry.kind == "symlink":
                path.symlink_to(entry.payload.decode())
            else:
                path.write_bytes(entry.payload)


def _remote_git(workspace: Any, cwd: str, command: str):
    result = workspace.execute_command(command, cwd=cwd, timeout=60.0)
    if result.exit_code != 0:
        raise RuntimeError(result.stderr or result.stdout or command)
    return result


@dataclass(frozen=True)
class RemoteGitWorkspaceCheckpoint:
    """Exact checkpoint stored as a temporary git tree in an isolated runtime.

    Formal L2 runs inside one prewarmed SWE-bench agent-server container per
    case. A tree object captures tracked and non-ignored untracked files while
    preserving the original HEAD.
    """

    workspace: Any
    cwd: str
    head_sha: str
    tree_sha: str

    @classmethod
    def capture(cls, workspace: Any, cwd: str) -> "RemoteGitWorkspaceCheckpoint":
        inside = _remote_git(workspace, cwd, "git rev-parse --is-inside-work-tree")
        if inside.stdout.strip() != "true":
            raise RuntimeError(f"formal L2 requires an isolated git workspace: {cwd}")
        head = _remote_git(workspace, cwd, "git rev-parse HEAD").stdout.strip()
        # Include new files in the tree, then return the index to its ordinary
        # unstaged state without changing the worktree.
        _remote_git(workspace, cwd, "git add -A")
        tree = _remote_git(workspace, cwd, "git write-tree").stdout.strip()
        _remote_git(workspace, cwd, f"git reset --mixed {head}")
        return cls(workspace=workspace, cwd=cwd, head_sha=head, tree_sha=tree)

    def restore(self) -> None:
        _remote_git(self.workspace, self.cwd, f"git reset --hard {self.head_sha}")
        # The target is a disposable per-case Docker workspace, never the
        # user's checkout. Exact restoration requires removing files created
        # after the checkpoint before materializing its saved tree.
        _remote_git(self.workspace, self.cwd, "git clean -fd")
        _remote_git(
            self.workspace,
            self.cwd,
            f"git read-tree --reset -u {self.tree_sha}",
        )
        _remote_git(self.workspace, self.cwd, f"git reset --mixed {self.head_sha}")


class ConversationRestoreAdapter(Protocol):
    """Backend-specific creation of a clean conversation from a saved prefix."""

    def preflight_restore(self, snapshot: "AgentRuntimeSnapshot") -> Mapping[str, bool]: ...

    def restore_conversation(self, snapshot: "AgentRuntimeSnapshot") -> Mapping[str, bool]: ...


@dataclass(frozen=True)
class AgentRuntimeSnapshot:
    """Everything except the filesystem needed to restart before one action."""

    conversation_events: tuple[Any, ...]
    agent_state: Mapping[str, Any]
    action_observation_history: tuple[Mapping[str, Any], ...]
    tool_state: Mapping[str, Any]
    execution_cursor: int
    remaining_step_budget: int
    remaining_token_budget: int | None
    excluded_event_ids: tuple[str, ...] = ()

    @classmethod
    def capture(
        cls,
        *,
        conversation: Any,
        action_observation_history: Sequence[Mapping[str, Any]],
        tool_state: Mapping[str, Any],
        execution_cursor: int,
        remaining_step_budget: int,
        remaining_token_budget: int | None,
        offending_event_ids: Sequence[str] = (),
    ) -> "AgentRuntimeSnapshot":
        state = conversation.state
        excluded = tuple(str(value) for value in offending_event_ids if str(value))
        present_ids = {
            str(value)
            for event in state.events
            for value in (
                getattr(event, "id", None), getattr(event, "tool_call_id", None)
            )
            if value is not None
        }
        overlap = set(excluded) & present_ids
        if overlap:
            raise AssertionError(
                "offending action/observation is already present in clean snapshot: "
                + ",".join(sorted(overlap))
            )
        return cls(
            # The caller captures from the ActionEvent callback before the
            # callback chain persists the offending action. Therefore this is
            # exactly the clean prefix required by the locator-selected step.
            conversation_events=tuple(
                copy_event_for_checkpoint(event) for event in state.events
            ),
            agent_state=copy.deepcopy(dict(state.agent_state)),
            action_observation_history=tuple(
                copy.deepcopy(list(action_observation_history))
            ),
            tool_state=copy.deepcopy(dict(tool_state)),
            execution_cursor=int(execution_cursor),
            remaining_step_budget=int(remaining_step_budget),
            remaining_token_budget=(
                int(remaining_token_budget)
                if remaining_token_budget is not None else None
            ),
            excluded_event_ids=excluded,
        )

    @property
    def audit_digest(self) -> str:
        payload = {
            "conversation_events": [str(event) for event in self.conversation_events],
            "agent_state": dict(self.agent_state),
            "action_observation_history": list(self.action_observation_history),
            "tool_state": dict(self.tool_state),
            "execution_cursor": self.execution_cursor,
            "remaining_step_budget": self.remaining_step_budget,
            "remaining_token_budget": self.remaining_token_budget,
            "excluded_event_ids": self.excluded_event_ids,
        }
        return hashlib.sha256(
            json.dumps(payload, default=str, sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class FullTransactionalCheckpoint:
    """Atomic workspace + agent state checkpoint used by new L2.

    The SDK-specific adapter must create a new conversation from the captured
    event prefix. Appending feedback to the old conversation is deliberately
    not supported by this contract.
    """

    error_step: int
    workspace_checkpoint: Any
    runtime_snapshot: AgentRuntimeSnapshot
    conversation_adapter: ConversationRestoreAdapter

    def __post_init__(self) -> None:
        if self.error_step < 1:
            raise ValueError("transaction checkpoint error_step must be positive")
        if self.runtime_snapshot.execution_cursor != self.error_step:
            raise ValueError(
                "runtime snapshot cursor must point to the locator-selected step"
            )

    def restore(self) -> Mapping[str, bool]:
        result = {
            "workspace": False,
            "conversation": False,
            "action_observation": False,
            "tool_state": False,
            "cursor": False,
            "budget": False,
        }
        runtime_components = (
            "conversation", "action_observation", "tool_state", "cursor", "budget"
        )
        try:
            ready = dict(
                self.conversation_adapter.preflight_restore(self.runtime_snapshot)
            )
        except Exception as exc:
            logger.warning("transaction preflight raised %s", type(exc).__name__)
            return result
        # Do not touch the filesystem unless the SDK adapter can restore every
        # non-filesystem component. This is the prepare phase of the transaction.
        if not all(ready.get(name) is True for name in runtime_components):
            logger.warning(
                "transaction preflight missing components: %s",
                [name for name in runtime_components if ready.get(name) is not True],
            )
            return result
        try:
            self.workspace_checkpoint.restore()
            result["workspace"] = True
        except Exception as exc:
            logger.warning("transaction workspace restore raised %s", type(exc).__name__)
            return result
        try:
            restored = dict(
                self.conversation_adapter.restore_conversation(self.runtime_snapshot)
            )
        except Exception as exc:
            logger.warning("transaction conversation restore raised %s", type(exc).__name__)
            return result
        # Each component is independently auditable; no optimistic default.
        for name in runtime_components:
            result[name] = restored.get(name) is True
        if not all(result.values()):
            logger.warning(
                "transaction restore missing components: %s",
                [name for name, ok in result.items() if not ok],
            )
        return result
