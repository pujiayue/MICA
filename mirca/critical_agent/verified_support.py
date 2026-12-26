"""Accumulate independent successful training tasks, serialized across lanes."""

from contextlib import contextmanager
import fcntl
import json
import re


def overlap(left, right):
    a, b = (set(re.findall(r"\w+", s.lower())) for s in (left, right))
    return len(a & b) / max(1, len(a | b))


@contextmanager
def support(manager, key, report, source):
    """Keep a proposal pending until two distinct external validations support it."""
    if (
        not source
        or not source.get("task_id")
        or source.get("training_event") != "official_ca_recovery"
        or not source.get("source_trajectory_sha256")
        or not source.get("validation_protocol")
    ):
        raise ValueError("missing verified training provenance")
    folder = manager.skills_dir
    path = folder / ".pending_support.json"
    with (folder / ".proposal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.exists() else {}

        def persist():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False))
            tmp.replace(path)

        pending = state.setdefault(key, {})
        pending.setdefault(source["task_id"], dict(text=report, source=source))
        persist()
        if len(pending) < 2:
            yield []
            return
        yield list(pending.values())
        state.pop(key)
        persist()
