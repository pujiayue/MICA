#!/usr/bin/env python3
"""Task-scoped, bounded Act-only retry for a confirmed Harmony HTTP failure.

This operational entrypoint leaves the frozen experiment files untouched. It
does not repair prose, reject valid responses, inject prompts, change sampling,
or select the best of multiple valid generations. Only the exact known server
header-parser exception is retried, using the original completion arguments.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import uuid

REVISION = "act_harmony_http_retry_v1"
MAX_EXTRA_CALLS = 2
KNOWN_ERROR = "unexpected tokens remaining in message header"


def request_fingerprint(messages):
    """Hash messages without persisting prompts; fail closed on any mutation."""
    def encode(value):
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        raise TypeError(type(value).__name__)
    payload = json.dumps(messages, default=encode, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def audit(event):
    path = Path(os.environ["MICA_ACT_TRANSPORT_AUDIT"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(event, time=time.time(), pid=os.getpid(), revision=REVISION)
    with path.open("a") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def known_header_failure(exc):
    return (KNOWN_ERROR in str(exc)
            and type(exc).__name__ == "InternalServerError")


def transport_class(base, record=audit, max_extra_calls=MAX_EXTRA_CALLS):
    if not 0 <= max_extra_calls <= MAX_EXTRA_CALLS:
        raise ValueError("Act transport retry limit must be in [0, 2]")

    class BoundedActTransportLLM(base):
        def completion(self, messages, tools=None, *args, **kwargs):
            identifier = uuid.uuid4().hex
            original = None
            for extra in range(max_extra_calls + 1):
                if original is not None and request_fingerprint(messages) != original:
                    record({"call_id": identifier, "event": "input_mutation_refused"})
                    raise RuntimeError("Harmony retry refused: original messages mutated")
                # Calls, tool definitions and generation kwargs pass through
                # unchanged. The SDK's ordinary retry policy stays in force.
                before = request_fingerprint(messages)
                try:
                    response = super().completion(messages, tools, *args, **kwargs)
                except Exception as exc:
                    if not known_header_failure(exc):
                        raise
                    if original is None:
                        original = before
                    record({"call_id": identifier, "event": "harmony_http_failure",
                            "extra_call": extra, "request_sha256": original,
                            "exception_type": type(exc).__name__,
                            "retry": extra < max_extra_calls})
                    if extra == max_extra_calls:
                        raise
                    continue
                if extra:
                    record({"call_id": identifier, "event": "transport_recovered",
                            "extra_calls": extra, "request_sha256": original})
                return response
    return BoundedActTransportLLM


def install():
    import mica.act_agent.tool_name_compat as compat
    original = compat.with_harmony_tool_name_compat

    @lru_cache(maxsize=8)
    def factory(base, reject_fragments=False):
        return transport_class(original(base, reject_fragments=reject_fragments))
    compat.with_harmony_tool_name_compat = factory


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: yingboyun_act_transport_compat.py FROZEN_SCRIPT [args]")
    target = Path(sys.argv[1]).resolve(strict=True)
    if target.name != "run_ca_rewind_loop.py":
        raise SystemExit("Refuse non-experiment entrypoint")
    sys.path.insert(0, str(target.parent.parent))
    sys.path.insert(1, str(target.parent))
    install()
    audit({"event": "entrypoint_installed", "frozen_entrypoint": str(target),
           "max_extra_calls": MAX_EXTRA_CALLS,
           "sampling_and_messages_unchanged": True})
    sys.argv = sys.argv[1:]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
