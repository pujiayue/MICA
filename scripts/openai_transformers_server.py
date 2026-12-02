#!/usr/bin/env python3
"""Small OpenAI-compatible chat API backed by Transformers."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    # OpenHands may send OpenAI multimodal content blocks even when every
    # block is plain text.  The Transformers chat template only needs text.
    content: str | list[dict[str, Any]] | None = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = Field(default=2048, alias="max_completion_tokens")
    stop: str | list[str] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None


def _apply_stop(text: str, stop: str | list[str] | None) -> str:
    if not stop:
        return text
    stops = [stop] if isinstance(stop, str) else stop
    cut = len(text)
    for marker in stops:
        if marker:
            idx = text.find(marker)
            if idx >= 0:
                cut = min(cut, idx)
    return text[:cut]


def _parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL):
        function_match = re.search(
            r"<function=([^>]+)>(.*?)</function>", body, flags=re.DOTALL
        )
        if not function_match:
            continue
        name, parameters = function_match.groups()
        arguments = {}
        for key, value in re.findall(
            r"<parameter=([^>]+)>(.*?)</parameter>", parameters, flags=re.DOTALL
        ):
            value = value.strip()
            try:
                arguments[key.strip()] = json.loads(value)
            except json.JSONDecodeError:
                arguments[key.strip()] = value
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    content = re.sub(
        r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL
    ).strip()
    return content, calls


def create_app(args: argparse.Namespace) -> FastAPI:
    app = FastAPI(title="MICA Transformers OpenAI API")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        experts_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()
    generation_lock = threading.Lock()

    def check_auth(authorization: str | None) -> None:
        if args.api_key and authorization != f"Bearer {args.api_key}":
            raise HTTPException(status_code=401, detail="invalid api key")

    @app.get("/v1/models")
    def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        return {
            "object": "list",
            "data": [{"id": args.served_model_name, "object": "model", "owned_by": "mica"}],
        }

    @app.post("/v1/chat/completions")
    def chat(
        req: ChatCompletionRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        check_auth(authorization)
        messages = []
        for message in req.messages:
            row = message.model_dump()
            content = row.get("content")
            if isinstance(content, list):
                row["content"] = "".join(
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict) and block.get("type", "text") == "text"
                )
            for tool_call in row.get("tool_calls") or []:
                function = tool_call.get("function") if isinstance(tool_call, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if isinstance(arguments, str):
                    try:
                        function["arguments"] = json.loads(arguments)
                    except json.JSONDecodeError:
                        function["arguments"] = {"value": arguments}
            messages.append(row)
        template_kwargs = {"enable_thinking": False}
        if req.chat_template_kwargs:
            template_kwargs.update(req.chat_template_kwargs)
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=req.tools,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        max_new_tokens = req.max_tokens or 2048
        try:
            with generation_lock, torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    do_sample=req.temperature > 0,
                    pad_token_id=tokenizer.eos_token_id,
                )
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise HTTPException(status_code=503, detail="generation out of memory") from exc
        new_tokens = output[0, inputs["input_ids"].shape[-1] :]
        content = tokenizer.decode(new_tokens, skip_special_tokens=True)
        content = _apply_stop(content, req.stop)
        content, tool_calls = _parse_tool_calls(content)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        completion_tokens = int(new_tokens.shape[-1])
        message = {"role": "assistant", "content": content or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": args.served_model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", default="Qwen3.6-35B-A3B")
    parser.add_argument("--api-key", default="token-mica")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
