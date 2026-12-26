"""Check actual SDK delivery in isolated, single-trajectory Base and VEP workers."""

import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

VERSION = "base_vep_delivery_v2"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def system_text(messages):
    chunks = []
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else message.role
        if str(role) != "system":
            continue
        content = message.get("content") if isinstance(message, dict) else message.content
        if isinstance(content, str):
            chunks.append(content)
        else:
            for part in content or []:
                text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                if text is not None:
                    chunks.append(text)
    return "\n".join(chunks)


def assert_delivery(text, prefix):
    if not prefix or not text.startswith(prefix + "\n\n") or text.count(prefix) != 1:
        raise RuntimeError(
            "L3 actual system message must begin with the full sealed prefix exactly once"
        )


def install(output_dir=None, *, base=False):
    from mirca.evaluation.dual_agent_runner import DualAgentRunner
    from openhands.sdk import Agent, LLM
    from openhands.sdk.event import SystemPromptEvent

    if getattr(DualAgentRunner.run, "_mirca_delivery_guard_version", None) == VERSION:
        return
    if "system_prompt" not in Agent.model_fields:
        raise RuntimeError("SDK has no supported inline system_prompt field")
    if output_dir is None:
        if "--output-dir" not in sys.argv:
            raise RuntimeError("L3 worker output directory missing")
        output_dir = sys.argv[sys.argv.index("--output-dir") + 1]
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    active = {
        "prefix": None,
        "actor_llms": [],
        "system_events": 0,
        "request_attempts": 0,
        "wire_request_attempts": 0,
        "completed_responses": 0,
    }
    original_run = DualAgentRunner.run
    signature = inspect.signature(original_run)
    original_init = Agent.__init__
    original_init_state = Agent.init_state

    def audit(phase, **data):
        record = dict(
            version=VERSION,
            base=base,
            phase=phase,
            pid=os.getpid(),
            at=time.time(),
            task_id=active.get("task_id"),
            prefix_sha256=sha(active["prefix"]),
            system_events=active["system_events"],
            request_attempts=active["request_attempts"],
            wire_request_attempts=active["wire_request_attempts"],
            completed_responses=active["completed_responses"],
            **data,
        )
        with (output / "l3_system_prompt_delivery_audit.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary = output / "l3_system_prompt_delivery_latest.json.tmp"
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(output / "l3_system_prompt_delivery_latest.json")

    @functools.wraps(original_init)
    def initialize_agent(self, *args, **kwargs):
        prefix = active["prefix"]
        if prefix is None:
            return original_init(self, *args, **kwargs)
        if "system_prompt" not in kwargs or "system_message" in kwargs:
            raise RuntimeError("Unexpected L3 Agent constructor; refusing silent prompt fallback")
        full = kwargs["system_prompt"]
        if not full.strip():
            raise RuntimeError("Missing actor system prompt")
        if not base:
            assert_delivery(full, prefix)
        active["prompt"] = full
        original_init(self, *args, **kwargs)
        if self.static_system_message != full:
            raise RuntimeError("SDK rendered a different L3 system prompt")
        active["actor_llms"].append(self.llm)
        (output / "l3_initial_system_prompt.txt").write_text(full)
        audit(
            "agent_constructed",
            full_system_prompt_sha256=sha(full),
            base_system_prompt_sha256=sha(full if base else full[len(prefix) + 2 :]),
            supported_keyword="system_prompt",
            supplied_text_preserved_verbatim=True,
        )

    def check_message(text):
        if not text.startswith(active["prompt"]):
            raise RuntimeError("Actor system instructions changed before delivery")
        if not base:
            assert_delivery(text, active["prefix"])

    @functools.wraps(original_init_state)
    def initialize_state(self, state, on_event):
        if active["prefix"] is None:
            return original_init_state(self, state, on_event)

        def checked_event(event):
            if isinstance(event, SystemPromptEvent):
                text = event.system_prompt.text
                check_message(text)
                if text != self.static_system_message:
                    raise RuntimeError("SDK initial system event differs from constructed prompt")
                active["system_events"] += 1
                audit(
                    "initial_system_event",
                    full_system_prompt_sha256=sha(text),
                    conversation_id=str(state.id),
                    prefix_occurrences=0 if base else text.count(active["prefix"]),
                )
            return on_event(event)

        return original_init_state(self, state, checked_event)

    def wrap_request(original, method):
        @functools.wraps(original)
        def request(self, messages, *args, **kwargs):
            actor = active["prefix"] is not None and any(
                self is llm for llm in active["actor_llms"]
            )
            if not actor:
                return original(self, messages, *args, **kwargs)
            text = system_text(messages)
            check_message(text)
            active["request_attempts"] += 1
            audit(
                "model_request_preflight",
                request_method=method,
                full_system_prompt_sha256=sha(text),
                prefix_occurrences=0 if base else text.count(active["prefix"]),
            )
            result = original(self, messages, *args, **kwargs)
            active["completed_responses"] += 1
            audit(
                "model_response_received",
                request_method=method,
                full_system_prompt_sha256=sha(text),
                prefix_occurrences=0 if base else text.count(active["prefix"]),
            )
            return result

        return request

    original_transport = LLM._transport_call

    @functools.wraps(original_transport)
    def transport(self, *args, **kwargs):
        actor = active["prefix"] is not None and any(self is llm for llm in active["actor_llms"])
        if actor:
            messages = kwargs.get("messages")
            if messages is None:
                raise RuntimeError("SDK transport has no inspectable messages")
            text = system_text(messages)
            check_message(text)
            active["wire_request_attempts"] += 1
            audit(
                "model_transport_preflight",
                full_system_prompt_sha256=sha(text),
                prefix_occurrences=0 if base else text.count(active["prefix"]),
            )
        return original_transport(self, *args, **kwargs)

    @functools.wraps(original_run)
    def run(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        prefix = bound.arguments.get("pre_case_prefix")
        if not isinstance(prefix, str) or (prefix != "" if base else not prefix.strip()):
            raise RuntimeError("Unexpected experience prefix for this arm")
        if active["prefix"] is not None:
            raise RuntimeError("Nested L3 worker run is unsupported")
        active.update(
            prefix=prefix,
            task_id=bound.arguments.get("task_id"),
            actor_llms=[],
            system_events=0,
            request_attempts=0,
            wire_request_attempts=0,
            completed_responses=0,
        )
        try:
            audit("precase_started")
            result = original_run(self, *args, **kwargs)
            verified = (
                active["system_events"] >= 1
                and active["completed_responses"] >= 1
                and active["wire_request_attempts"] >= 1
            )
            audit("run_finished", delivery_verified=verified)
            if not verified:
                raise RuntimeError(
                    "L3 actual system event and completed model request evidence absent"
                )
            return result
        except BaseException as exc:
            audit("run_error", delivery_verified=False, error_type=type(exc).__name__)
            raise
        finally:
            active["prefix"] = None
            active["actor_llms"] = []

    Agent.__init__ = initialize_agent
    Agent.init_state = initialize_state
    for method in ("completion", "responses"):
        if hasattr(LLM, method):
            setattr(LLM, method, wrap_request(getattr(LLM, method), method))
    LLM._transport_call = transport
    run._mirca_delivery_guard_version = VERSION
    DualAgentRunner.run = run
