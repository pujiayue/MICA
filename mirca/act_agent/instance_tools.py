"""One isolated SWE image per trajectory. No host checkout or credentials are mounted."""

from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from unittest.mock import patch

from .workspace_paths import rewrite_workspace_references

# OpenHands executors are registered at process scope. Never mix two case
# transports in one process. Parallel workers must use separate processes.
_LOCK = threading.Lock()

# This program runs under the instance's own Python, including on old SWE images.
EDITOR = """
import json,sys,pathlib,hashlib
a=json.load(sys.stdin)
p=pathlib.Path(a["path"]).resolve()
cmd=a["command"]
assert p.is_absolute()
# Rewind prefixes and subsequent edits share this instance-private stack.
history=pathlib.Path("/tmp/.mirca-edit")/hashlib.sha256(str(p).encode()).hexdigest()
def save(content):
    history.mkdir(parents=True,exist_ok=True)
    with (history/("%08d"%len(list(history.iterdir())))).open("x") as h:
        json.dump(content,h)
if cmd=="view":
    if p.is_dir():
        print("\\n".join(sorted(str(x) for x in p.iterdir())[:500]))
    else:
        lines=p.read_text().splitlines()
        i,j=a.get("view_range") or (1,-1)
        j=len(lines) if j==-1 else j
        print("\\n".join("%6d\\t%s"%(n,s) for n,s in enumerate(lines[i-1:j],i)))
elif cmd=="create":
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as out: out.write(a["file_text"])
    save(None)
    print("Created",p)
elif cmd in ("str_replace","insert"):
    old=p.read_text()
    if cmd=="str_replace":
        x=a["old_str"]
        if not x or old.count(x)!=1: raise ValueError("expected exactly one old_str match, found %d"%old.count(x))
        new=old.replace(x,a.get("new_str") or "",1)
    else:
        lines=old.split("\\n")
        i=a["insert_line"]
        if not 0<=i<=len(lines): raise IndexError(i)
        lines.insert(i,a["new_str"])
        new="\\n".join(lines)
    p.write_text(new)
    save(old)
    print("Edited",p)
elif cmd=="undo_edit":
    items=sorted(history.iterdir()) if history.exists() else []
    if not items: raise ValueError("no edit to undo")
    last=items[-1]
    old=json.loads(last.read_text())
    if old is None: p.unlink()
    else: p.write_text(old)
    last.unlink()
    print("Undid last edit",p)
else: raise ValueError("unsupported editor operation: "+cmd)
"""


def action_record(event):
    data = event.action.model_dump(mode="json", exclude_none=True)
    return json.dumps(data, ensure_ascii=False)


def decode(step, task_id):
    kind = step.action_type
    raw = step.action_content
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    if kind == "terminal":
        action = payload if isinstance(payload, dict) else {"command": raw}
        if not action.get("command") or action.get("is_input"):
            raise ValueError("cannot restore missing or interactive command")
    elif kind == "file_editor":
        if not isinstance(payload, dict) or not payload.get("path"):
            raise ValueError("missing file editor arguments")
        action = payload
    elif kind in {"think", "task_tracker", "finish", "planning", "reasoning"}:
        return kind, {}
    else:
        raise ValueError("unreplayable tool " + kind)
    key = "path" if kind == "file_editor" else "command"
    action[key] = rewrite_workspace_references(action[key], "/testbed", task_id)
    return kind, action


class Instance:
    def __init__(self, task, commit, workspace, audit):
        self.task, self.commit = task, commit
        self.work = str(Path(workspace).resolve())
        self.audit = Path(audit)
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        self.cid = ""
        if not re.fullmatch("[a-f0-9]{7,40}", commit):
            raise ValueError("invalid initial revision")

    def log(self, **event):
        with self.audit.open("a") as file:
            file.write(json.dumps({"container": self.cid, **event}) + "\n")

    def run(self, *args, data=None, check=True, timeout=300):
        out = subprocess.run(
            ["docker", "exec", "-i", self.cid, *args],
            input=data or "",
            text=True,
            errors="replace",
            capture_output=True,
            timeout=timeout,
        )
        if out.returncode >= 125 or (out.returncode and check):
            raise RuntimeError(
                f"SWE instance execution failed ({out.returncode}): {(out.stderr or out.stdout)[-600:]}"
            )
        return out

    def start(self, image):
        self.cid = subprocess.check_output(
            [
                "docker",
                "create",
                "--pull=never",
                "--network=none",
                "--security-opt=no-new-privileges",
                "--pids-limit",
                "512",
                "--cap-drop=ALL",
                "--workdir",
                "/testbed",
                "--env",
                "CUDA_VISIBLE_DEVICES=",
                "--env",
                "PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
                "--env",
                "PYTHONPATH=/testbed/src:/testbed",
                "--entrypoint",
                "sleep",
                image,
                "infinity",
            ],
            text=True,
            timeout=300,
        ).strip()
        subprocess.run(["docker", "start", self.cid], check=True, capture_output=True, timeout=120)
        self.run(
            "bash",
            "-ec",
            """
            git config --global --add safe.directory /testbed
            git reset --hard "$1"
            git clean -fd
            mkdir -p "$(dirname "$2")"
            ln -s /testbed "$2"
            test -x /opt/miniconda3/envs/testbed/bin/python
        """,
            "init",
            self.commit,
            self.work,
        )
        self.log(image=image, base=self.commit, network="none", mounts=[])

    def edit(self, action):
        return self.run("python", "-c", EDITOR, data=json.dumps(action), check=False)

    def diff(self):
        return self.run(
            "bash",
            "-ec",
            'git add -N -- . && git diff --no-ext-diff --binary "$1" -- .',
            "capture",
            self.commit,
        ).stdout

    def restore(self, prefix):
        for step in prefix:
            kind, action = decode(step, self.task)
            rc = 0
            if kind == "file_editor":
                rc = self.edit(action).returncode
            if kind == "terminal":
                # Reproduce state changes in the same container and preserve cwd
                # and exported variables across commands. Never run the text on the host.
                output = self.run(
                    "bash",
                    "-c",
                    """
                    if [ -f /tmp/.mirca-env ]; then source /tmp/.mirca-env; fi
                    if [ -f /tmp/.mirca-cwd ]; then cd "$(cat /tmp/.mirca-cwd)" || exit 125; fi
                    eval "$1"
                    rc=$?
                    pwd >/tmp/.mirca-cwd
                    export -p | grep -Ev ' (PWD|OLDPWD|SHLVL|BASHOPTS|SHELLOPTS)=' > /tmp/.mirca-env
                    exit "$rc"
                    """,
                    "prefix",
                    action["command"],
                    check=False,
                )
                rc = output.returncode
            self.log(
                step=step.step_index,
                kind=kind,
                exit=rc,
                action_sha256=hashlib.sha256(step.action_content.encode()).hexdigest(),
            )
            observed = step.observation or ""
            expected = re.search(
                r"(?:exit code|exit status|exit_code)[^0-9]{0,10}(\d+)", observed, re.I
            )
            if expected and int(expected[1]) != rc:
                raise RuntimeError(f"prefix diverged at {step.step_index}: exit {rc}")
            if (
                rc
                and not expected
                and not re.search(
                    r"error|failed|exception|traceback|not found|no match", observed, re.I
                )
            ):
                raise RuntimeError(f"unexplained prefix failure at {step.step_index}: {rc}")
        self.prefix_sha256 = hashlib.sha256(self.diff().encode()).hexdigest()
        self.log(restored_steps=len(prefix), prefix_patch_sha256=self.prefix_sha256)

    def record_final_diff(self, patch):
        """A nonempty patch may consist entirely of pre-existing prefix edits."""
        digest = hashlib.sha256((patch or "").encode()).hexdigest()
        changed = digest != self.prefix_sha256
        self.log(
            final_patch_sha256=digest,
            nonempty=bool((patch or "").strip()),
            changed_since_restore=changed,
        )
        return changed

    def syntax_error(self):
        code = """import ast,subprocess,sys,os
for path in subprocess.check_output(["git","diff","--name-only","-z",sys.argv[1]]).decode().split("\\0"):
    if path.endswith(".py") and os.path.isfile(path): ast.parse(open(path,"rb").read(),path)
"""
        out = self.run("python", "-c", code, self.commit, check=False)
        return (out.stderr or "python syntax check failed") if out.returncode else None

    def connect(self, stack):
        from openhands.tools.terminal import impl
        from openhands.tools.file_editor.impl import FileEditorExecutor, FileEditorObservation
        from .act_agent import ActAgent
        from .replay_engine import StepLevelReplayEngine

        temp = stack.enter_context(tempfile.TemporaryDirectory())
        shell = Path(temp) / "instance-shell"
        shell.write_text(
            "#!/usr/bin/env python3\nimport os,sys\n"
            "os.execvp('docker',['docker','exec','-i','-w',"
            + repr(self.work)
            + ",'--env','TERM=xterm-256color','--env','PS1='+os.environ.get('PS1',''),'--env','PS2=',"
            + repr(self.cid)
            + ",'bash','--noprofile','--norc']+sys.argv[1:])\n"
        )
        shell.chmod(0o700)

        def force(fn):
            def wrapper(*args, **kwargs):
                bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                bound.arguments.update(terminal_type="subprocess", shell_path=str(shell))
                return fn(*bound.args, **bound.kwargs)

            return wrapper

        def edit(editor, action, conversation=None):
            data = action.model_dump(mode="json", exclude_none=True)
            out = self.edit(data)
            self.log(tool="file_editor", command=data["command"], exit=out.returncode)
            return FileEditorObservation.from_text(
                text=(out.stdout + out.stderr)[:32000] or "OK",
                command=action.command,
                is_error=out.returncode != 0,
            )

        terminal = impl.TerminalExecutor.__call__

        def call(executor, action, conversation=None):
            obs = terminal(executor, action, conversation=conversation)
            self.log(
                tool="terminal",
                action_sha256=hashlib.sha256(action.command.encode()).hexdigest(),
                error=bool(obs.is_error),
            )
            return obs

        for obj, attr, replacement in [
            (impl, "create_terminal_session", force(impl.create_terminal_session)),
            (impl.TerminalExecutor, "__init__", force(impl.TerminalExecutor.__init__)),
            (impl.TerminalExecutor, "__call__", call),
            (FileEditorExecutor, "__call__", edit),
            (ActAgent, "_capture_final_patch", lambda agent, workspace: self.diff()),
            (StepLevelReplayEngine, "_capture_final_patch", lambda agent, workspace: self.diff()),
        ]:
            stack.enter_context(patch.object(obj, attr, replacement))


@contextmanager
def instance_tools(task, commit, workspace, audit, prefix=()):
    from run_ca_rewind_loop import _instance_image_candidates

    image = next(
        (
            x
            for x in _instance_image_candidates(task)
            if x.startswith("swebench/")
            and subprocess.run(
                ["docker", "image", "inspect", x], capture_output=True, timeout=60
            ).returncode
            == 0
        ),
        None,
    )
    if not image:
        raise RuntimeError("Missing local official SWE-bench image for " + task)
    box = Instance(task, commit, workspace, audit)
    with _LOCK:
        try:
            box.start(image)
            box.restore(prefix)
            with ExitStack() as stack:
                box.connect(stack)
                yield box
        finally:
            if re.fullmatch("[0-9a-f]{64}", box.cid):
                subprocess.run(
                    ["docker", "rm", "-f", box.cid], check=True, capture_output=True, timeout=120
                )
