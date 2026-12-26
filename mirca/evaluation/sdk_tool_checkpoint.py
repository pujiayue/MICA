"""In-memory snapshots of the local SDK's terminal/editor/task executors.

Shell state may contain secrets: it is NEVER included in experiment/audit JSON.
Private temporary files only bridge the same-host PTY and Python; fail closed
for active jobs or unknown stateful executors. External services are unsupported.
"""
import copy
import os
from pathlib import Path
import re
import shlex
import tempfile


def _shell_file(session, command):
    from openhands.tools.terminal.definition import TerminalAction
    if session.is_running():
        raise RuntimeError("terminal has an in-flight command")
    fd, name = tempfile.mkstemp(prefix="mirca-shell-state-")
    os.close(fd)
    path = Path(name)
    try:
        result = session.execute(TerminalAction(command=command(shlex.quote(name))))
        if result.is_error or getattr(result, "exit_code", 0) not in (None, 0):
            raise RuntimeError("terminal checkpoint command failed")
        return path.read_text()
    finally:
        path.unlink(missing_ok=True)


def _capture_terminal(session):
    text = _shell_file(session, lambda target:
        "{ jobs -pr; printf '\\n__MIRCA_VARS__\\n'; declare -p; "
        "printf '\\n__MIRCA_FUNCS__\\n'; declare -f; alias -p; "
        "printf 'cd -- %q\\n' \"$PWD\"; umask -p; set +o; shopt -p; true; } > " + target)
    jobs, rest = text.split("\n__MIRCA_VARS__\n", 1)
    if jobs.strip():
        raise RuntimeError("background jobs cannot be transactionally restored")
    declarations, functions = rest.split("\n__MIRCA_FUNCS__\n", 1)
    # Bash process/PTY internals and readonly variables belong to the new shell.
    kept = []
    last_name = "header"
    for line in re.split(r"(?m)(?=^declare -[^ ]+ [A-Za-z_][A-Za-z0-9_]*(?:=|$))", declarations):
        if not line.strip():
            continue
        match = re.match(r"declare -([^ ]+) ([A-Za-z_][A-Za-z0-9_]*)(?:=|$)", line)
        if not match:
            raise RuntimeError(f"unsupported shell declaration after {last_name}; prefix_codes={[ord(c) for c in line[:8]]}")
        flags, name = match.groups()
        last_name = name
        if "r" in flags or name.startswith("BASH") or name in {
            "_", "PIPESTATUS", "FUNCNAME", "GROUPS", "DIRSTACK", "PPID", "UID",
            "EUID", "SHELLOPTS", "PS1", "PS2", "PS4", "PROMPT_COMMAND", "LINENO",
            "SECONDS", "RANDOM", "SRANDOM", "SHLVL", "HISTCMD",
        }:
            continue
        kept.append(line)
    return "\n".join(kept) + "\n" + functions


def capture_tools(conversation):
    saved = {}
    for name, tool in conversation.agent.tools_map.items():
        executor = tool.executor
        if executor is None:
            continue
        if hasattr(executor, "session"):
            saved[name] = ("terminal", _capture_terminal(executor.session))
        elif hasattr(executor, "editor"):
            saved[name] = ("editor", copy.deepcopy(executor.editor))
        elif hasattr(executor, "_task_list"):
            saved[name] = ("task_tracker", copy.deepcopy(executor._task_list))
        elif name not in {"finish", "think"}:
            raise RuntimeError(f"no transactional state adapter for {name}")
    return saved


def restore_tools(conversation, saved):
    conversation._ensure_agent_ready()
    for name, (kind, value) in saved.items():
        executor = conversation.agent.tools_map[name].executor
        if kind == "terminal":
            fd, filename = tempfile.mkstemp(prefix="mirca-shell-restore-")
            try:
                with os.fdopen(fd, "w") as handle:
                    handle.write(value)
                from openhands.tools.terminal.definition import TerminalAction
                observation = executor.session.execute(TerminalAction(
                    command="source " + shlex.quote(filename)))
                if observation.is_error or getattr(observation, "exit_code", 0) not in (None, 0):
                    return False
            finally:
                Path(filename).unlink(missing_ok=True)
        elif kind == "editor":
            executor.editor = copy.deepcopy(value)
        elif kind == "task_tracker":
            executor._task_list = copy.deepcopy(value)
            executor._save_tasks()
        else:
            return False
    return True
