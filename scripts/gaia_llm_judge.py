#!/usr/bin/env python3
"""Label GAIA predictions as resolved/unresolved with an OpenAI-compatible judge."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are a strict GAIA answer judge. Compare the assistant's final
answer with the reference answer for the given question. Accept semantically
equivalent wording, formatting, units, and ordering only when all required
entities, numbers, dates, and constraints are correct. Do not award credit for
an unsupported guess or a partially correct multi-part answer. Return JSON only:
{"resolved": true|false, "reason": "brief reason"}."""


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # The producer may still be appending the final JSONL record.
            if index == len(lines) - 1:
                continue
            raise
    return rows


def fields(row: dict[str, Any]) -> tuple[str, str, str, str]:
    result = row.get("test_result") if isinstance(row.get("test_result"), dict) else {}
    instance = row.get("instance") if isinstance(row.get("instance"), dict) else {}
    instance_id = str(row.get("instance_id") or instance.get("task_id") or "")
    question = str(
        row.get("instruction")
        or instance.get("Question")
        or instance.get("question")
        or ""
    )
    answer = str(result.get("model_answer") or result.get("model_answer_raw") or "")
    reference = str(
        result.get("ground_truth")
        or instance.get("Final answer")
        or instance.get("final_answer")
        or ""
    )
    return instance_id, question, answer, reference


def parse_json(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                value = json.loads(match.group(0))
            except json.JSONDecodeError:
                value = None
        else:
            value = None
        if value is None:
            # Qwen occasionally emits the required boolean and then truncates
            # only the free-text reason.  Preserve the explicit verdict rather
            # than retrying forever; never infer a verdict when the boolean is
            # absent.
            verdict = re.search(
                r'(?i)["\']?resolved["\']?\s*[:=]\s*(true|false|resolved|unresolved)',
                text,
            )
            if verdict is None:
                raise
            value = {
                "resolved": verdict.group(1).lower() in {"true", "resolved"},
                "reason": "judge emitted an explicit verdict with a truncated reason",
            }
    if not isinstance(value, dict):
        raise ValueError("judge response lacks boolean 'resolved'")
    # Be tolerant to capitalization and an explicit categorical verdict while
    # still refusing to infer anything from prose that contains no verdict.
    lowered = {str(key).lower(): item for key, item in value.items()}
    if "resolved" in lowered and "resolved" not in value:
        value["resolved"] = lowered["resolved"]
    if "resolved" not in value and "verdict" in lowered:
        categorical = str(lowered["verdict"]).strip().lower()
        if categorical in {"resolved", "correct", "pass", "passed"}:
            value["resolved"] = True
        elif categorical in {"unresolved", "incorrect", "fail", "failed"}:
            value["resolved"] = False
    resolved = value.get("resolved")
    if isinstance(resolved, str) and resolved.lower() in {
        "true", "false", "resolved", "unresolved", "correct", "incorrect"
    }:
        value["resolved"] = resolved.lower() in {"true", "resolved", "correct"}
    if not isinstance(value.get("resolved"), bool):
        raise ValueError("judge response lacks boolean 'resolved'")
    return value


def judge_one(
    row: dict[str, Any], base_url: str, api_key: str, model: str, timeout: int
) -> dict[str, Any]:
    instance_id, question, answer, reference = fields(row)
    prompt = json.dumps(
        {"question": question, "assistant_answer": answer, "reference_answer": reference},
        ensure_ascii=False,
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    content = body["choices"][0]["message"]["content"]
    verdict = parse_json(content)
    return {
        "instance_id": instance_id,
        "status": "resolved" if verdict["resolved"] else "unresolved",
        "resolved": verdict["resolved"],
        "reason": str(verdict.get("reason") or ""),
        "judge_model": model,
        "judge_temperature": 0,
        "question": question,
        "model_answer": answer,
        "reference_answer": reference,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", default=os.getenv("GAIA_JUDGE_BASE_URL", "http://127.0.0.1:8010"))
    parser.add_argument("--api-key", default=os.getenv("GAIA_JUDGE_API_KEY", "EMPTY"))
    parser.add_argument("--model", default=os.getenv("GAIA_JUDGE_MODEL", "Qwen3.6-35B-A3B"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = read_rows(args.input)
    if args.dry_run:
        print(json.dumps({"rows": len(rows), "sample": fields(rows[0]) if rows else None}))
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        completed = {
            str(row.get("instance_id")): row for row in read_rows(args.output)
        }
    pending = [row for row in rows if fields(row)[0] not in completed]
    with args.output.open("a", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    judge_one, row, args.base_url, args.api_key, args.model, args.timeout
                )
                for row in pending
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
    print(json.dumps({"existing": len(completed), "judged": len(pending), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
