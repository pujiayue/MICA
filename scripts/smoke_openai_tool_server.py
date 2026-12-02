#!/usr/bin/env python3
"""Fail-closed health and native tool-call smoke test for an OpenAI endpoint."""

from __future__ import annotations

import argparse
import json
import urllib.request


def request(url: str, api_key: str, payload: dict[str, object] | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    headers = {"Authorization": f"Bearer {api_key}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, data=body, headers=headers), timeout=300) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="token-mica")
    parser.add_argument("--health-only", action="store_true")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    models = request(base_url + "/models", args.api_key)
    served = [str(item.get("id")) for item in models.get("data", [])]
    if args.model not in served:
        raise SystemExit(f"expected model {args.model!r}; served={served!r}")
    if args.health_only:
        print(json.dumps({"status": "ok", "model": args.model}))
        return 0

    payload: dict[str, object] = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": "Call the echo_ready tool exactly once with text mica-ready. Do not answer in prose.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "echo_ready",
                    "description": "Return a readiness token.",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "tool_choice": "required",
        "max_completion_tokens": 256,
    }
    result = request(base_url + "/chat/completions", args.api_key, payload)
    try:
        tool_calls = result["choices"][0]["message"]["tool_calls"]
        call = tool_calls[0]
        name = call["function"]["name"]
        arguments = json.loads(call["function"]["arguments"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"native tool-call smoke failed: {exc}; response={result!r}") from exc
    if name != "echo_ready" or arguments.get("text") != "mica-ready":
        raise SystemExit(f"unexpected tool call: name={name!r} arguments={arguments!r}")
    print(json.dumps({"status": "ok", "model": args.model, "tool": name}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
