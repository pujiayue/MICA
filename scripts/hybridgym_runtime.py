"""HybridGym IssueLocalization runtime for the user supplied 750/750 protocol.

Gold patches are consumed only by the CPU grader and the explicitly train-only
diagnosis path. This module never passes a dataset row to the Act prompt.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(os.getenv("MIRCA_HYBRID_ROOT", "runtime/hybridgym")).resolve()
DATA = ROOT / "hybridgym_1500_protocol"
CODE = Path(__file__).resolve().parents[1]
VENDOR = CODE / "integrations/openhands-benchmarks/vendor/software-agent-sdk"
sys.path[:0] = [str(CODE), str(CODE / "scripts")] + [
    str(VENDOR / p)
    for p in ("openhands-sdk", "openhands-tools", "openhands-workspace", "openhands-agent-server")
]
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROFILE = dict(
    max_iterations=30,
    temperature=0.0,
    top_p=1.0,
    max_output_tokens=8192,
    request_timeout=900,
    condenser_max_tokens=45000,
    condenser_max_size=240,
    condenser_keep_first=2,
    per_request_seed=None,
    prefix_caching=False,
    dtype="bfloat16",
    max_model_len=65536,
)
MODELS = {
    "qwen35_4b": "Qwen3.5-4B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen36_35b_a3b": "Qwen3.6-35B-A3B",
    "gptoss20b": "gpt-oss-20b",
}


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp." + str(os.getpid()))
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2))
    temporary.replace(path)


def append(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with path.open("a") as output:
            output.write(json.dumps(payload, ensure_ascii=True, default=str) + "\n")
            output.flush()
            os.fsync(output.fileno())


def clean_rows(path):
    result = {}
    for row in read_jsonl(path):
        if not row.get("error") and not row.get("metadata", {}).get("error"):
            result[row["instance_id"]] = row
    return result


def load_dataset():
    from hybridgym_protocol import validate_population, split_cases

    manifest = json.loads((DATA / "SOURCE_MANIFEST.json").read_text())
    assert sha(DATA / "hybridgym_issue_localize_1500.jsonl") == manifest["dataset_sha256"]
    train = (DATA / "train.txt").read_text().splitlines()
    test = (DATA / "test.txt").read_text().splitlines()
    for split in ("train", "test"):
        expected = manifest.get(f"{split}_sha256")
        if not expected or sha(DATA / f"{split}.txt") != expected:
            raise ValueError(f"Missing or mismatched {split} hash in private SOURCE_MANIFEST.json")
    assert len(train) == len(set(train)) == len(test) == len(set(test)) == 750
    assert not set(train) & set(test)
    rows = read_jsonl(DATA / "hybridgym_issue_localize_1500.jsonl")
    validate_population(rows)
    if split_cases(rows) != (train, test):
        raise ValueError("not the frozen HybridGym-Issue split")
    if manifest.get("instruction_sha256") != sha(DATA / "instruction_template.txt"):
        raise ValueError("run the prepare stage to bind your instruction template")
    official_module()
    data = {row["instance_id"]: row for row in rows}
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+", k) for k in data)
    assert len(rows) == len(data) == 1500 and set(data) == set(train) | set(test)
    for field, key in (("repo", "repository_count"), ("base_commit", "base_commit_count")):
        if key in manifest and len({row[field] for row in rows}) != manifest[key]:
            raise ValueError(f"Unexpected {field} count in the supplied split")
    for row in rows:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", row["repo"])
        assert all(x not in (".", "..") for x in row["repo"].split("/"))
        assert re.fullmatch(r"[0-9a-f]{40}", row["base_commit"])
        assert row["PASS_TO_PASS"] == row["FAIL_TO_PASS"] == []
    return data, train, test


def official_module():
    path = DATA / "eval_localize.py"
    if sha(path) != "36d0415bf14285e4796ac2bcec27c8060648d6ef631934106fb4f910a81505a9":
        raise ValueError("official evaluator hash mismatch")
    spec = importlib.util.spec_from_file_location("pinned_hybrid_official", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verdict(instance, patch):
    """CPU-only, using the unchanged official evaluator's functions."""
    if not patch.strip():
        return "empty"
    evaluator = official_module()
    changes = evaluator.parse_git_patch(patch)
    hit = bool(evaluator.patch2file_paths(instance["patch"]) & {x["filename"] for x in changes})
    if not hit:
        return "wrong_localization"
    return (
        "correct"
        if all(evaluator.check_add_comments_only(x) for x in changes)
        else "wrong_comments"
    )


def command(args, *, cwd=None, timeout=600):
    completed = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        errors="surrogateescape",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Infrastructure command failed ({completed.returncode}): {args[:4]}\n{completed.stdout[-2500:]}"
        )
    return completed.stdout


def prepare_workspace(task, directory):
    """Cache only source commits, materialize a fresh checkout for every run."""
    repo = task["repo"]
    cache = ROOT / "repos" / (repo.replace("/", "__") + ".git")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            command(["git", "init", "--bare", str(cache)])
        exists = (
            subprocess.run(
                [
                    "git",
                    "--git-dir",
                    str(cache),
                    "cat-file",
                    "-e",
                    task["base_commit"] + "^{commit}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        directory.mkdir(parents=True, exist_ok=False)
        if exists:
            archive = subprocess.Popen(
                ["git", "--git-dir", str(cache), "archive", task["base_commit"]],
                stdout=subprocess.PIPE,
            )
            try:
                extract = subprocess.run(
                    ["tar", "-x", "-C", str(directory)],
                    stdin=archive.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                )
                archive.stdout.close()
                assert extract.returncode == 0 and archive.wait(timeout=30) == 0
            finally:
                if archive.poll() is None:
                    archive.kill()
        else:
            # Cloud hosts can reach GitHub's official codeload endpoint even
            # when github.com:443 times out. The pinned commit is the URL and
            # archive root; this path never uses the held-out reference patch.
            commit = task["base_commit"]
            url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
            source_cache = ROOT / "source_archives"
            source_cache.mkdir(parents=True, exist_ok=True)
            archive_path = source_cache / f"{repo.replace('/', '__')}_{commit}.tar.gz"
            if not archive_path.exists():
                temporary = archive_path.with_suffix(f".tmp.{os.getpid()}")
                try:
                    command(
                        [
                            "curl",
                            "--fail",
                            "--location",
                            "--retry",
                            "2",
                            "--connect-timeout",
                            "8",
                            "--max-time",
                            "900",
                            "--output",
                            str(temporary),
                            url,
                        ],
                        timeout=2800,
                    )
                    entries = command(["tar", "-tzf", str(temporary)], timeout=180).splitlines()
                    # GitHub uses the current repository name in the archive
                    # root even when the pinned dataset uses an old repo name
                    # (for example edgedb -> gel, dbt-core -> dbt).
                    prefix = entries[0] if entries else ""
                    if (
                        not prefix.endswith(f"-{commit}/")
                        or "/" in prefix[:-1]
                        or not all(entry.startswith(prefix) for entry in entries)
                    ):
                        raise RuntimeError(f"Unexpected codeload archive root for {repo}@{commit}")
                    temporary.replace(archive_path)
                finally:
                    temporary.unlink(missing_ok=True)
            command(
                ["tar", "-xzf", str(archive_path), "--strip-components=1", "-C", str(directory)],
                timeout=900,
            )
    command(["git", "init", "-q", str(directory)])
    command(["git", "-C", str(directory), "add", "-A"])
    command(
        [
            "git",
            "-C",
            str(directory),
            "-c",
            "user.name=OpenHands Eval",
            "-c",
            "user.email=eval@example.invalid",
            "commit",
            "-q",
            "-m",
            "Initial commit",
        ]
    )
    return directory


def actual_patch(workspace):
    command(["git", "-C", str(workspace), "add", "-A"])
    # Match the official completion path: binary artifacts do not become a
    # semantic localization prediction. Exclude normal generated runtime noise.
    names = command(["git", "-C", str(workspace), "diff", "--cached", "--numstat", "-z"]).split(
        "\0"
    )
    for entry in names:
        if not entry:
            continue
        pieces = entry.split("\t", 2)
        if len(pieces) != 3:
            continue
        plus, minus, name = pieces
        if (
            plus == "-"
            or minus == "-"
            or "__pycache__" in Path(name).parts
            or name.endswith((".pyc", ".log"))
        ):
            subprocess.run(["git", "-C", str(workspace), "reset", "-q", "--", name], check=True)
    return command(["git", "-C", str(workspace), "diff", "--cached", "--no-color"])


def run_act(
    task,
    model_key,
    base_url,
    output_dir,
    *,
    feedback="",
    old_workspace="",
    old_steps=(),
    temperature=0.0,
    prefix="",
):
    from importlib.metadata import version

    if any(version(name) != "1.12.0" for name in ("openhands-sdk", "openhands-tools")):
        raise RuntimeError(
            "HybridGym-Issue needs OpenHands SDK and tools 1.12.0 (docs/HybridGym.md)"
        )
    from openhands.sdk import Agent, Conversation, LLM, Tool
    from openhands.sdk.context.condenser import LLMSummarizingCondenser
    from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from openhands.tools.terminal import TerminalTool
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep

    if prefix and (feedback or old_steps or old_workspace or temperature != 0):
        raise ValueError("VEP only runs on a fresh task")
    if prefix:

        class PrimedAgent(Agent):
            @property
            def prompt_dir(self) -> str:
                # The SDK resolves templates relative to the concrete class.
                return str(Path(sys.modules[Agent.__module__].__file__).parent / "prompts")

            @property
            def static_system_message(self):
                return prefix + "\n\n" + super().static_system_message

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    case = task["instance_id"]
    work = ROOT / "workspaces" / (case + "_" + uuid.uuid4().hex[:10])
    prepare_workspace(task, work)
    trajectory = output_dir / "trajectory.jsonl"
    events_path = output_dir / "events.jsonl"
    recorder = TrajectoryRecorder(trajectory)
    description = (
        (DATA / "instruction_template.txt")
        .read_text()
        .format(
            workspace_dir=work,
            workspace_dir_name=task["repo"] + "__" + str(task["pull_number"]),
            problem_statement=task["problem_statement"],
        )
    )
    if feedback:
        summary = "\n".join(
            f"Step {s.step_index} [{s.action_type}] {s.action_content[:700]}\nObservation: {s.observation[:700]}"
            for s in list(old_steps)[-8:]
        )
        addendum = (
            "\n\nThe previous attempt failed.\nRecent trajectory:\n" + summary + "\n\n" + feedback
        )
        if old_workspace:
            addendum = addendum.replace(old_workspace, str(work))
        # Also translate workspace paths from any earlier bounded redo.
        addendum = re.sub(
            re.escape(str(ROOT / "workspaces")) + r"/[A-Za-z0-9_.-]+", str(work), addendum
        )
        description += addendum + "\nPlease redo the localization task and leave your comments."
    assert not task.get("patch") or task["patch"] not in description, (
        "Gold patch entered Act prompt"
    )
    recorder.start(
        uuid.uuid4().hex, case, description, "HybridGym-IssueLocalization", MODELS[model_key]
    )
    save(
        output_dir / "act_input_audit.json",
        {
            "profile": {**PROFILE, "temperature": temperature},
            "prompt_sha256": hashlib.sha256(description.encode()).hexdigest(),
            "redo_feedback_sha256": hashlib.sha256(feedback.encode()).hexdigest()
            if feedback
            else None,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "gold_patch_in_prompt": False,
            "model": MODELS[model_key],
            "base_url": base_url,
            "workspace": str(work),
        },
    )
    llm = LLM(
        model="openai/" + MODELS[model_key],
        api_key=os.environ.get("MIRCA_LLM_API_KEY", "local-placeholder"),
        base_url=base_url,
        temperature=temperature,
        top_p=1.0,
        max_output_tokens=8192,
        timeout=900,
        seed=None,
        usage_id="agent",
        caching_prompt=False,
        disable_vision=True,
        log_completions=True,
    )
    completions = [0]

    def log_completion(filename, data):
        completions[0] += 1
        path = output_dir / "llm_agent" / Path(filename).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)

    llm.telemetry.set_log_completions_callback(log_completion)
    condenser_llm = LLM(
        model="openai/" + MODELS[model_key],
        api_key=os.environ.get("MIRCA_LLM_API_KEY", "local-placeholder"),
        base_url=base_url,
        temperature=temperature,
        top_p=1.0,
        max_output_tokens=8192,
        timeout=900,
        seed=None,
        usage_id="condenser",
        caching_prompt=False,
        disable_vision=True,
    )
    condenser = LLMSummarizingCondenser(
        llm=condenser_llm, max_tokens=45000, max_size=240, keep_first=2
    )
    actor_cls = PrimedAgent if prefix else Agent
    agent = actor_cls(
        llm=llm,
        tools=[
            Tool(name=TerminalTool.name),
            Tool(name=FileEditorTool.name),
            Tool(name=TaskTrackerTool.name),
        ],
        condenser=condenser,
    )
    responses, pending, steps = set(), {}, []
    finished = False
    prefix_events = []

    def event_callback(event):
        nonlocal finished
        if prefix and type(event).__name__ == "SystemPromptEvent":
            text = event.system_prompt.text
            if not text.startswith(prefix + "\n\n") or text.count(prefix) != 1:
                raise RuntimeError("VEP system prefix delivery failed")
            prefix_events.append(hashlib.sha256(text.encode()).hexdigest())
        with events_path.open("a") as stream:
            stream.write(event.model_dump_json() + "\n")
        if (
            isinstance(event, (ActionEvent, MessageEvent))
            and event.source == "agent"
            and event.llm_response_id
        ):
            responses.add(str(event.llm_response_id))
        if isinstance(event, ActionEvent):
            action = event.action.model_dump() if event.action is not None else {}
            thought = " ".join(t.text for t in (event.thought or []))
            step = TrajectoryStep.create(
                len(steps) + 1,
                event.tool_name or "unknown",
                json.dumps(action, ensure_ascii=True),
                "",
                raw_llm_output=event.reasoning_content or thought,
                metadata={
                    "tool_call_id": str(event.tool_call_id),
                    "llm_response_id": str(event.llm_response_id),
                },
            )
            steps.append(step)
            pending[str(event.tool_call_id)] = step
            recorder.record_step(step)
            if event.tool_name == "finish":
                finished = True
        elif isinstance(event, MessageEvent) and event.source == "agent":
            message = event.llm_message
            text = " ".join(getattr(part, "text", "") for part in message.content)
            step = TrajectoryStep.create(
                len(steps) + 1,
                "message",
                text,
                "",
                raw_llm_output=text,
                metadata={
                    "event_kind": "assistant_message_without_tool_call",
                    "llm_response_id": str(event.llm_response_id),
                },
            )
            steps.append(step)
            recorder.record_step(step)
        elif isinstance(event, ObservationEvent):
            step = pending.pop(str(event.tool_call_id), None)
            if step is not None:
                step.observation = event.observation.text
                recorder.record_observation(step.step_id, step.observation)

    conversation = None
    error = None
    try:
        conversation = Conversation(
            agent=agent,
            workspace=str(work),
            callbacks=[event_callback],
            persistence_dir=str(output_dir / "conversation"),
            max_iteration_per_run=30,
        )
        conversation.send_message(description)
        if prefix and len(prefix_events) != 1:
            raise RuntimeError("expected exactly one initial VEP system event")
        continuation = 0
        while completions[0] < 30 and not finished:
            before = len(list(conversation.state.events))
            conversation.max_iteration_per_run = 30 - completions[0]
            # Agent/Conversation Pydantic validation recreates Telemetry. Bind
            # the callback only AFTER send_message has initialized the real LLM.
            conversation.agent.llm.telemetry.set_log_completions_callback(log_completion)
            conversation.run()
            completions[0] = max(completions[0], len(responses))
            status = str(
                getattr(
                    conversation.state.execution_status,
                    "value",
                    conversation.state.execution_status,
                )
            ).lower()
            if finished or completions[0] >= 30 or status == "stuck":
                break
            after = len(list(conversation.state.events))
            if status == "error":
                if after == before:
                    raise RuntimeError("SDK ERROR with no new events")
                continue
            last = next(
                (
                    e
                    for e in reversed(list(conversation.state.events))
                    if isinstance(e, (ActionEvent, MessageEvent)) and e.source == "agent"
                ),
                None,
            )
            if isinstance(last, MessageEvent):
                continuation += 1
                text = (
                    "Please continue working on the task on whatever approach you think is suitable.\n"
                    "If you think you have solved the task, please first send your answer to user\n"
                    "through message and then finish the interaction.\n"
                    "IMPORTANT: YOU SHOULD NEVER ASK FOR HUMAN HELP."
                )
                if continuation >= 2:
                    text += (
                        '\nIf you want to give up, use the "finish" tool to finish the interaction.'
                    )
                conversation.send_message(text)
            elif after == before:
                raise RuntimeError("SDK made no progress before exhausting its budget")
        assert len(responses) <= completions[0] <= 30, "Act response-budget audit failed"
        if not completions[0]:
            raise RuntimeError("no model response was recorded")
        if prefix:
            if len(prefix_events) != 1:
                raise RuntimeError("repeated VEP system event")
            save(
                output_dir / "prefix_delivery.json",
                dict(
                    prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                    system_sha256=prefix_events[0],
                    system_events=1,
                ),
            )
        patch = actual_patch(work)
    except Exception as exception:
        patch = ""
        error = repr(exception)
    finally:
        if conversation is not None:
            conversation.close()
        recorder.finish(success=error is None, final_patch=patch, error=error)
        shutil.rmtree(work)
    return {
        "instance_id": case,
        "test_result": {"git_patch": patch},
        "metadata": {
            "model": MODELS[model_key],
            **PROFILE,
            "temperature": temperature,
            "iterations": completions[0],
            "finish_tool_called": finished,
            "error": error,
            "workspace": str(work),
            "actual_response_events": len(responses),
            "budget_counter_revision": "post_sdk_initialization_callback_v2",
        },
        "trajectory": str(trajectory),
        "events": str(events_path),
        "error": error,
        "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest() if prefix else None,
    }


def finalize(output, selected, destination):
    import collections

    selected = list(selected)
    rows = clean_rows(output)
    rows = {case: rows[case] for case in selected if case in rows}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    semantic = destination / "output.semantic.jsonl"
    semantic.write_text(
        "".join(json.dumps(rows[c], ensure_ascii=True) + "\n" for c in selected if c in rows)
    )
    counts = collections.Counter(
        verdict(row["instance"], row["test_result"]["git_patch"]) for row in rows.values()
    )
    summary = {
        "target": len(selected),
        "denominator": len(rows),
        "correct": counts["correct"],
        "empty": counts["empty"],
        "wrong_localization": counts["wrong_localization"],
        "wrong_comments": counts["wrong_comments"],
        "missing": sorted(set(selected) - set(rows)),
        "infrastructure_rows": sum(
            bool(r.get("error") or r.get("metadata", {}).get("error")) for r in read_jsonl(output)
        ),
        "official_evaluator_sha256": sha(DATA / "eval_localize.py"),
    }
    if rows:
        raw = subprocess.run(
            [sys.executable, str(DATA / "eval_localize.py"), "--output-file", str(semantic)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        (destination / "official_eval_report.txt").write_text(raw.stdout + raw.stderr)
        assert raw.returncode == 0
        for label, key in [
            ("Correct", "correct"),
            ("Empty", "empty"),
            ("Wrong localization", "wrong_localization"),
            ("Wrong comments", "wrong_comments"),
        ]:
            match = re.search(re.escape(label) + r" percentage: .*\((\d+)/(\d+)\)", raw.stdout)
            assert match and (int(match[1]), int(match[2])) == (summary[key], len(rows)), (
                label,
                raw.stdout,
            )
    save(destination / "eval_summary.json", summary)
    return summary
