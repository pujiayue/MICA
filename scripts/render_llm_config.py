#!/usr/bin/env python3
"""Render a secret-free local OpenHands LLM config from environment values."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "model": os.environ.get("MIRCA_LLM_MODEL", "openai/Qwen3.6-35B-A3B"),
        "base_url": os.environ.get("MIRCA_LLM_BASE_URL", "http://127.0.0.1:8010/v1"),
        "api_key": os.environ.get("MIRCA_LLM_API_KEY", "local-placeholder"),
        "temperature": 1.0,
        "top_p": 0.95,
        "max_output_tokens": 8192,
        "timeout": 900,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    os.chmod(args.output, 0o600)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
