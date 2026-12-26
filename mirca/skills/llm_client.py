"""
LLM client for skills extraction (OpenAI-compatible, supports vLLM at localhost:8000).
Includes a MockLLM for unit tests that require no GPU/API.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("MIRCA_SKILLS_MODEL", "openai/Qwen3.6-35B-A3B")
DEFAULT_BASE_URL = os.environ.get("MIRCA_VLLM_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("MIRCA_VLLM_KEY", "EMPTY")


class LLMClient:
    """
    Thin wrapper around OpenAI client that calls a vLLM-hosted model.
    Falls back gracefully if the server is unavailable.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 300.0,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        self._init_kwargs = dict(base_url=base_url, api_key=api_key, timeout=timeout)

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI
            self._client = OpenAI(
                **self._init_kwargs,
                http_client=httpx.Client(trust_env=False),
            )
        return self._client

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat messages and return the text response."""
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        return resp.choices[0].message.content or ""

    def extract_json(self, prompt: str, system: Optional[str] = None) -> Any:
        """
        Call LLM and parse the first JSON block from the response.
        Returns the parsed object, or None on failure.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or ""
        return _parse_json_from_text(raw)

    def is_available(self) -> bool:
        """Quick health check: returns True if vLLM responds."""
        try:
            import httpx
            with httpx.Client(trust_env=False) as c:
                resp = c.get(
                    self._init_kwargs["base_url"].rstrip("/") + "/models",
                    timeout=3.0,
                    headers={"Authorization": f"Bearer {self._init_kwargs['api_key']}"},
                )
            return resp.status_code == 200
        except Exception:
            return False


class MockLLMClient:
    """
    Deterministic mock LLM for unit tests — no API calls, no GPU needed.
    Returns minimal valid JSON responses for each call type.
    """

    def __init__(self, **_):
        self.call_log: list[str] = []

    def chat(self, messages: list[dict], **_) -> str:
        prompt = messages[-1]["content"] if messages else ""
        self.call_log.append(prompt[:80])
        return self._mock_response(prompt)

    def extract_json(self, prompt: str, system: Optional[str] = None) -> Any:
        raw = self._mock_response(prompt)
        return _parse_json_from_text(raw)

    def is_available(self) -> bool:
        return True

    def _mock_response(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        if "extract" in prompt_lower and "skill" in prompt_lower:
            return json.dumps([{
                "name": "mock_coding_skill",
                "document": "Mock skill for unit tests. Apply when fixing a Python bug.",
                "content": "1. Read the error\n2. Locate the faulty line\n3. Apply fix\n4. Run tests",
                "actions": ["bash", "file_read", "file_edit"],
            }])
        if "filter" in prompt_lower or "quality" in prompt_lower:
            return json.dumps({"keep": True, "reason": "mock: always keep"})
        if "merge" in prompt_lower:
            return json.dumps({
                "name": "mock_merged_skill",
                "document": "Merged mock skill",
                "content": "1. Step one\n2. Step two",
                "actions": ["bash"],
            })
        return json.dumps({"result": "mock", "ok": True})


def _parse_json_from_text(text: str) -> Any:
    """Extract the first JSON block (list or object) from LLM output."""
    if not text:
        return None
    # Strip <think>...</think> blocks (Qwen3 style)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # try ```json ... ``` block
    m = re.search(r"```(?:json)?\s*([\[{].*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # try direct parse first (when response_format=json_object is used)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # try raw JSON from first [ or {
    for start_char, end_char in [("[", "]"), ("{", "}")]:
        idx = text.find(start_char)
        if idx != -1:
            # find matching close
            depth = 0
            for i, ch in enumerate(text[idx:], idx):
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[idx: i + 1])
                        except json.JSONDecodeError:
                            break
    logger.debug("Could not parse JSON from LLM output: %s", text[:200])
    return None


def make_llm_client(mock: bool = False, **kwargs) -> LLMClient | MockLLMClient:
    """Factory: return real or mock LLM client."""
    if mock:
        return MockLLMClient(**kwargs)
    return LLMClient(**kwargs)
