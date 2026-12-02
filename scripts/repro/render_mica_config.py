#!/usr/bin/env python3
"""Render a portable MICA recovery config from the formal environment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from paths import REPO_ROOT, RUNTIME_ROOT


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("swe_lite", "swe_verified"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = os.getenv("MICA_LLM_MODEL", "openai/Qwen3.6-35B-A3B")
    plain_model = model.removeprefix("openai/")
    base_url = os.getenv("MICA_LLM_BASE_URL", "http://127.0.0.1:8010/v1")
    critical_base_url = os.getenv("MICA_CRITICAL_LLM_BASE_URL", base_url)
    error_locator_base_url = os.getenv("MICA_ERROR_LOCATOR_BASE_URL", base_url)
    judge_base_url = os.getenv("MICA_JUDGE_LLM_BASE_URL", critical_base_url)
    api_key = os.getenv("MICA_LLM_API_KEY", "token-mica")
    attn_hook_url = os.getenv("MICA_ATTN_HOOK_SERVER_URL", "http://127.0.0.1:8011")
    hidden_hook_url = os.getenv("MICA_HS_HOOK_SERVER_URL", "http://127.0.0.1:8012")
    benchmark = "swebench_lite" if args.dataset == "swe_lite" else "swebench_verified"
    text = f"""llm:
  act_agent:
    model: {model!r}
    base_url: {base_url!r}
    api_key: {api_key!r}
    max_tokens: 8192
    temperature: 1.0
    top_p: 0.95
    top_k: null
    act_max_iterations: 500
    obs_max_chars: 4000
    obs_smart_truncate: true
    condenser_enabled: true
    condenser_max_size: 240
    condenser_keep_first: 2
  critical_agent:
    model: {plain_model!r}
    base_url: {critical_base_url!r}
    api_key: {api_key!r}
    max_tokens: 8192
    temperature: 0.6
    enable_thinking: true
  error_locator:
    model: {plain_model!r}
    base_url: {error_locator_base_url!r}
    api_key: {api_key!r}
    max_tokens: 4096
    temperature: 0.0
  judge:
    model: {plain_model!r}
    base_url: {judge_base_url!r}
    api_key: {api_key!r}
    max_tokens: 2048
    temperature: 0.0
paths:
  traj_dir: {str(RUNTIME_ROOT / 'trajectories')!r}
  skills_dir: {str(RUNTIME_ROOT / 'skills')!r}
  memory_dir: {str(RUNTIME_ROOT / 'memory')!r}
  eval_dir: {str(RUNTIME_ROOT / 'evaluation')!r}
benchmark:
  name: {benchmark!r}
probes:
  enabled: true
  require_direct_internal_hooks: true
  hook_dir: {str(RUNTIME_ROOT / 'hooks')!r}
  vllm_hook_path: {str(REPO_ROOT / 'third_party/vLLM-Hook')!r}
  model_config_dir: {str(REPO_ROOT / 'third_party/vLLM-Hook/model_configs')!r}
  attn_hook_server_url: {attn_hook_url!r}
  hs_hook_server_url: {hidden_hook_url!r}
logging:
  dir: {str(RUNTIME_ROOT / 'logs')!r}
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    os.chmod(args.output, 0o600)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
