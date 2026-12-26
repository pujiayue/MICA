"""Repair a known Harmony channel suffix without changing raw model evidence."""
import copy
import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)


def normalize_tool_name(name, registered):
    match = re.fullmatch(r"([A-Za-z0-9_]+)<\|channel\|>(?:commentary|analysis|final)", name)
    return match.group(1) if match and match.group(1) in registered else name


def repair_response(response, tools):
    registered = {tool.name for tool in tools or []}
    repairs = []
    for index, call in enumerate(response.message.tool_calls or []):
        name = call.name
        normalized = normalize_tool_name(name, registered)
        if normalized != name:
            repairs.append((index, name, normalized))
    if not repairs:
        return response
    result = copy.copy(response)
    result.message = copy.deepcopy(response.message)
    for index, original, normalized in repairs:
        result.message.tool_calls[index].name = normalized
        logger.warning("harmony_tool_name_repair response_id=%s original=%r normalized=%r",
                       getattr(response, "id", None), original, normalized)
    return result


def is_harmony_tool_fragment(message):
    if message.tool_calls:
        return False
    text = "".join(str(getattr(part, "text", "")) for part in message.content or []).strip()
    return bool(len(text) < 1000 and text.startswith(("<|start|>assistant", "<|channel|>"))
                and re.search(r"to=functions\.[A-Za-z_]+", text)
                and "<|channel|>" in text)


@lru_cache(maxsize=8)
def with_harmony_tool_name_compat(base_class, reject_fragments=False):
    class HarmonyToolNameLLM(base_class):
        def completion(self, messages, tools=None, *args, **kwargs):
            try:
                response = super().completion(messages, tools, *args, **kwargs)
            except Exception as exc:
                if not reject_fragments or "unexpected tokens remaining in message header" not in str(exc):
                    raise
                from openhands.sdk.llm.exceptions import FunctionCallValidationError
                logger.warning("harmony_server_header_parse_error exception_type=%s", type(exc).__name__)
                raise FunctionCallValidationError(
                    "The server could not parse the previous generated Harmony message header. "
                    "Regenerate a valid native tool call with JSON arguments; do not print protocol tokens. "
                    "The task has not finished.") from exc
            if reject_fragments and tools and is_harmony_tool_fragment(response.message):
                from openhands.sdk.llm.exceptions import FunctionCallValidationError
                logger.warning("harmony_tool_fragment_rejected response_id=%s raw_content=%r",
                               getattr(response, "id", None), response.message.content)
                raise FunctionCallValidationError(
                    "Your previous output was an incomplete Harmony tool-call header, not a final answer. "
                    "Use a registered native tool call with valid JSON arguments. "
                    "Do not emit protocol tokens or invent new tools. Continue the unfinished task.")
            return repair_response(response, tools)
    return HarmonyToolNameLLM
