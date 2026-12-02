import json
import os
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from openhands.sdk.llm import TextContent
from openhands.sdk.logger import get_logger
from openhands.sdk.tool import ToolExecutor


if TYPE_CHECKING:
    from openhands.sdk.conversation import LocalConversation
from openhands.tools.terminal.definition import (
    TerminalAction,
    TerminalObservation,
)
from openhands.tools.terminal.terminal.factory import create_terminal_session
from openhands.tools.terminal.terminal.terminal_session import (
    TerminalCommandStatus,
    TerminalSession,
)


logger = get_logger(__name__)


_ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
_IDLE_PYTHON_PROMPT = re.compile(r"(?:^|\n)(?:>>>|\.\.\.|In \[\d+\]:)\s*$")
_REPL_EXIT_INPUTS = {"", "C-c", "C-d", "reset", "exit", "exit()", "quit", "quit()"}


def _stdin_wait_risk(command: str) -> str | None:
    """Identify malformed non-interactive commands that will wait on the PTY.

    The terminal uses a persistent interactive shell, so an unfinished heredoc
    or a stdin-only ``sed`` invocation does not receive EOF.  Models sometimes
    emit either form and previously held a SWE worker for the full 600-second
    safety timeout while its GPU endpoint stayed idle.
    """
    lines = command.splitlines()
    for match in re.finditer(
        r"<<(?P<strip>-)?\s*(?P<quote>['\"]?)(?P<marker>[A-Za-z_][A-Za-z0-9_]*)"
        r"(?P=quote)",
        command,
    ):
        opener_line = command[: match.start()].count("\n")
        marker = match.group("marker")
        following = lines[opener_line + 1 :]
        closed = any(
            (line.lstrip("\t") if match.group("strip") else line) == marker
            for line in following
        )
        if not closed:
            return f"unterminated heredoc {marker}"

    # Only inspect a leading sed pipeline.  If sed has no input path and there
    # is no redirection/upstream producer, it waits forever on the interactive
    # PTY.  Normal `producer | sed ...` and `sed ... file` commands are allowed.
    first_segment = command.split("|", 1)[0].strip()
    if first_segment and "<" not in first_segment:
        try:
            tokens = shlex.split(first_segment, comments=False, posix=True)
        except ValueError:
            tokens = []
        if tokens and Path(tokens[0]).name == "sed":
            script_seen = False
            input_paths: list[str] = []
            index = 1
            while index < len(tokens):
                token = tokens[index]
                if token in {"-n", "--quiet", "--silent"}:
                    index += 1
                    continue
                if token in {"-e", "--expression"}:
                    script_seen = True
                    index += 2
                    continue
                if token.startswith("-e") and len(token) > 2:
                    script_seen = True
                    index += 1
                    continue
                if token.startswith("-") and not script_seen:
                    index += 1
                    continue
                if not script_seen:
                    script_seen = True
                else:
                    input_paths.append(token)
                index += 1
            if script_seen and not input_paths:
                return "sed has no input file or redirection"
    return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _workspace_guard_violation(command: str, workspace: Path) -> str | None:
    """Reject host-mutating shell actions that escape a SWE-bench worktree.

    Rewind worktrees are exported from official images but their terminal runs
    in the host mount namespace.  The model therefore must not navigate to or
    modify host paths.  Read-only inspection remains available; valid edits and
    tests inside the authoritative worktree are unchanged.
    """
    if not command.strip():
        return None

    # Persistent package-manager mutations always target the host environment.
    if re.search(
        r"\b(?:conda|mamba|micromamba|pip|pip3|apt|apt-get|yum|dnf)\s+"
        r"(?:install|remove|uninstall|update|upgrade|create|clean)\b",
        command,
        flags=re.IGNORECASE,
    ) or re.search(
        r"\bpython(?:3(?:\.\d+)?)?\s+-m\s+pip\s+"
        r"(?:install|uninstall|cache)\b",
        command,
        flags=re.IGNORECASE,
    ):
        return "host package-manager mutation"

    # Do not allow the persistent PTY to leave the case worktree.  Relative
    # navigation within the tree remains possible.
    for segment in re.split(r"(?:&&|\|\||[;\n])", command):
        try:
            tokens = shlex.split(segment, comments=False, posix=True)
        except ValueError:
            tokens = segment.strip().split()
        if "cd" not in tokens:
            continue
        index = tokens.index("cd")
        target = tokens[index + 1] if index + 1 < len(tokens) else "~"
        if target in {"~", "-", "$HOME", "${HOME}"}:
            return f"directory escape via cd {target}"
        if target.startswith("/") and not _is_within(
            Path(target).resolve(strict=False), workspace
        ):
            return f"directory escape via cd {target}"

    mutating = bool(
        re.search(
            r"\b(?:rm|mv|cp|install|touch|mkdir|rmdir|chmod|chown|ln|truncate|"
            r"dd|tee|patch)\b|(?:^|[^<])>{1,2}",
            command,
        )
        or re.search(r"\b(?:sed|perl)\b[^\n;&|]*\s-(?:[^\s]*i[^\s]*)\b", command)
        or re.search(r"\bfind\b[^\n;&|]*\s-(?:delete|exec|execdir)\b", command)
    )
    if not mutating:
        return None

    if re.search(r"(?:\$\{?HOME\}?|~)(?:/|\b)", command):
        return "write through HOME outside the case worktree"

    for raw_path in re.findall(r"(?<![A-Za-z0-9_])(/[^^\s;&|<>()`\"']+)", command):
        cleaned = raw_path.rstrip(",:)]}")
        if cleaned in {"/dev/null", "/dev/stdout", "/dev/stderr"}:
            continue
        if not _is_within(Path(cleaned).resolve(strict=False), workspace):
            return f"write outside case worktree: {cleaned}"
    return None


class TerminalExecutor(ToolExecutor[TerminalAction, TerminalObservation]):
    session: TerminalSession
    shell_path: str | None

    def __init__(
        self,
        working_dir: str,
        username: str | None = None,
        no_change_timeout_seconds: int | None = None,
        terminal_type: Literal["tmux", "subprocess"] | None = None,
        shell_path: str | None = None,
        full_output_save_dir: str | None = None,
    ):
        """Initialize TerminalExecutor with auto-detected or specified session type.

        Args:
            working_dir: Working directory for bash commands
            username: Optional username for the bash session
            no_change_timeout_seconds: Timeout for no output change
            terminal_type: Force a specific session type:
                         ('tmux', 'subprocess').
                         If None, auto-detect based on system capabilities
            shell_path: Path to the shell binary (for subprocess terminal type only).
                       If None, will auto-detect bash from PATH.
            full_output_save_dir: Path to directory to save full output
                                  logs and files, used when truncation is needed.
        """
        self.shell_path = shell_path
        resolved_working_dir = Path(working_dir).resolve(strict=False)
        self.workspace_guard_root: Path | None = None
        if (
            os.environ.get("MICA_TERMINAL_WORKSPACE_GUARD") == "1"
            or "/swebench_repos/image_" in str(resolved_working_dir)
        ):
            self.workspace_guard_root = resolved_working_dir
        self.session = create_terminal_session(
            work_dir=working_dir,
            username=username,
            no_change_timeout_seconds=no_change_timeout_seconds,
            terminal_type=terminal_type,
            shell_path=shell_path,
        )
        self.session.initialize()
        self.full_output_save_dir: str | None = full_output_save_dir
        logger.info(
            f"TerminalExecutor initialized with working_dir: {working_dir}, "
            f"username: {username}, "
            f"terminal_type: {terminal_type or self.session.__class__.__name__}"
        )

    def _export_envs(
        self, action: TerminalAction, conversation: "LocalConversation | None" = None
    ) -> None:
        if not action.command.strip():
            return

        if action.is_input:
            return

        # Get secrets from conversation
        env_vars = {}
        if conversation is not None:
            try:
                secret_registry = conversation.state.secret_registry
                env_vars = secret_registry.get_secrets_as_env_vars(action.command)
            except Exception:
                env_vars = {}

        if not env_vars:
            return

        export_statements = []
        for key, value in env_vars.items():
            export_statements.append(f"export {key}={json.dumps(value)}")
        exports_cmd = " && ".join(export_statements)

        logger.debug(f"Exporting {len(env_vars)} environment variables before command")

        # Execute the export command separately to persist env in the session
        _ = self.session.execute(
            TerminalAction(
                command=exports_cmd,
                is_input=False,
                timeout=action.timeout,
            )
        )

    def reset(self) -> TerminalObservation:
        """Reset the terminal session by creating a new instance.

        Returns:
            TerminalObservation with reset confirmation message
        """
        original_work_dir = self.session.work_dir
        original_username = self.session.username
        original_no_change_timeout = self.session.no_change_timeout_seconds

        self.session.close()
        self.session = create_terminal_session(
            work_dir=original_work_dir,
            username=original_username,
            no_change_timeout_seconds=original_no_change_timeout,
            terminal_type=None,  # Let it auto-detect like before
            shell_path=self.shell_path,
        )
        self.session.initialize()

        logger.info(
            f"Terminal session reset successfully with working_dir: {original_work_dir}"
        )

        return TerminalObservation.from_text(
            text=(
                "Terminal session has been reset. All previous environment "
                "variables and session state have been cleared."
            ),
            command="[RESET]",
            exit_code=0,
        )

    def __call__(
        self,
        action: TerminalAction,
        conversation: "LocalConversation | None" = None,
    ) -> TerminalObservation:
        if (
            self.workspace_guard_root is not None
            and not action.is_input
            and not action.reset
        ):
            stdin_risk = _stdin_wait_risk(action.command)
            if stdin_risk:
                logger.warning(
                    "MICA rejected terminal command that would wait for stdin: %s; command=%r",
                    stdin_risk, action.command,
                )
                return TerminalObservation.from_text(
                    text=(
                        "MICA_TERMINAL_STDIN_GUARD: command rejected because it "
                        f"would wait indefinitely for input ({stdin_risk}). "
                        "Provide a complete heredoc or an explicit input file."
                    ),
                    command=action.command,
                    exit_code=2,
                    is_error=True,
                )

        # A missing timeout is also unsafe: output-producing infinite loops
        # never hit the terminal's no-change timeout. Bound only benchmark
        # worktree commands; interactive input and other terminals retain
        # their original semantics.
        if (
            self.workspace_guard_root is not None
            and not action.is_input
            and action.command.strip()
        ):
            cap = float(os.environ.get("MICA_TERMINAL_TIMEOUT_CAP_SECONDS", "600"))
            if cap <= 0:
                raise ValueError("MICA_TERMINAL_TIMEOUT_CAP_SECONDS must be positive")
            if action.timeout is None or action.timeout > cap:
                logger.warning(
                    "Bounding SWE terminal timeout from %s to %ss for command %r",
                    action.timeout, cap, action.command,
                )
                action = action.model_copy(update={"timeout": cap})
        if (
            self.workspace_guard_root is not None
            and not action.is_input
            and not action.reset
        ):
            violation = _workspace_guard_violation(
                action.command, self.workspace_guard_root
            )
            if violation:
                logger.warning(
                    "MICA workspace guard rejected terminal action: %s; command=%r",
                    violation,
                    action.command,
                )
                return TerminalObservation.from_text(
                    text=(
                        "MICA_WORKSPACE_GUARD: command rejected because it would "
                        f"modify the experiment host ({violation}). Only modify "
                        f"files inside {self.workspace_guard_root}."
                    ),
                    command=action.command,
                    exit_code=126,
                    is_error=True,
                )

        # A model can accidentally leave the PTY at an interactive Python/IPython
        # prompt.  The terminal controller then waits for the private bash PS1
        # sentinel forever, while subsequent shell commands are parsed as Python.
        # Recover only when the REPL is visibly idle and the next action clearly
        # asks for a shell command (or tries to escape/reset the idle REPL).  Real
        # interactive input is otherwise left untouched.
        if not action.reset:
            try:
                screen = _ANSI_ESCAPE.sub("", self.session.terminal.read_screen())
            except Exception:
                screen = ""
            command = action.command.strip()
            recover_idle_repl = bool(_IDLE_PYTHON_PROMPT.search(screen)) and (
                not action.is_input or command in _REPL_EXIT_INPUTS
            )
            if recover_idle_repl:
                logger.warning(
                    "Recovering idle Python REPL before terminal action: %r",
                    command,
                )
                reset_result = self.reset()
                if action.is_input:
                    return reset_result.model_copy(
                        update={
                            "content": [
                                TextContent(
                                    text=(
                                        "Detected an idle Python REPL and restored a "
                                        "fresh bash session. Run the intended shell "
                                        "command now."
                                    )
                                )
                            ],
                            "command": "[AUTO-RECOVER PYTHON REPL]",
                        }
                    )

        # Validate field combinations
        if action.reset and action.is_input:
            raise ValueError("Cannot use reset=True with is_input=True")

        if action.reset or self.session._closed:
            reset_result = self.reset()

            # Handle command execution after reset
            if action.command.strip():
                command_action = TerminalAction(
                    command=action.command,
                    timeout=action.timeout,
                    is_input=False,  # is_input validated to be False when reset=True
                )
                self._export_envs(command_action, conversation)
                command_result = self.session.execute(command_action)

                # Extract text from content
                reset_text = reset_result.text
                command_text = command_result.text

                observation = command_result.model_copy(
                    update={
                        "content": [
                            TextContent(text=f"{reset_text}\n\n{command_text}")
                        ],
                        "command": f"[RESET] {action.command}",
                    }
                )
            else:
                # Reset only, no command to execute
                observation = reset_result
        else:
            # If env keys detected, export env values to bash as a separate action first
            self._export_envs(action, conversation)
            observation = self.session.execute(action)

        # The SDK calls this a hard timeout, but it only *returns* while the
        # command keeps running. For guarded SWE worktrees, actually send ^C so
        # the next agent action can use the terminal and GPU time is not lost.
        if (
            self.workspace_guard_root is not None
            and not action.is_input
            and self.session.prev_status is TerminalCommandStatus.HARD_TIMEOUT
            and observation.metadata.suffix.startswith(
                "\n[The command timed out after "
            )
            and not observation.is_error
        ):
            terminal_ready = False
            try:
                # Send an actual Ctrl+C through the PTY: SubprocessTerminal's
                # interrupt() signals the shell's process group, which may not
                # contain the foreground child. Wait for the prompt as proof.
                self.session.execute(
                    TerminalAction(command="C-c", is_input=True, timeout=10)
                )
                terminal_ready = (
                    self.session.prev_status is TerminalCommandStatus.COMPLETED
                )
            except Exception:
                logger.exception("Could not confirm SWE terminal recovery")
            logger.warning(
                "SWE command exceeded %ss; Ctrl+C sent; shell ready=%s; "
                "command=%r",
                action.timeout, terminal_ready, action.command,
            )
            observation = observation.model_copy(
                update={
                    "content": [
                        TextContent(
                            text=(
                                observation.text
                                + "\nMICA_TERMINAL_TIMEOUT_GUARD: command exceeded "
                                + f"{action.timeout}s; Ctrl+C sent; "
                                + f"shell ready={terminal_ready}. "
                                + "Check terminal state before retrying."
                            )
                        )
                    ],
                    "timeout": True,
                    "is_error": True,
                }
            )

        # Apply automatic secrets masking
        content_text = observation.text

        if content_text and conversation is not None:
            try:
                secret_registry = conversation.state.secret_registry
                masked_content = secret_registry.mask_secrets_in_output(content_text)
                if masked_content:
                    data = observation.model_dump(
                        exclude={"content", "full_output_save_dir"}
                    )
                    return TerminalObservation.from_text(
                        text=masked_content,
                        full_output_save_dir=self.full_output_save_dir,
                        **data,
                    )
            except Exception:
                pass

        return observation

    def close(self) -> None:
        """Close the terminal session and clean up resources."""
        if hasattr(self, "session"):
            self.session.close()
