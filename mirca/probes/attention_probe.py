"""Attention probe: wraps vLLM-Hook AttentionTracker."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from mirca.probes.base_probe import BaseProbe, ProbeResult
from mirca.probes.prompt_budget import mi_probe_goal_excerpt
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.utils.logging import get_logger

logger = get_logger("mirca.probes.attention")

VLLM_HOOK_PATH = os.environ.get("MIRCA_VLLM_HOOK_PATH", "vLLM-Hook")


class AttentionProbe(BaseProbe):
    """
    Extracts attention scores at a specific trajectory step.

    Wraps HookLLM with probe_hook_qk worker + attn_tracker analyzer.
    Computes two scores from the same QK cache via two analyze() calls:
      - attention_to_goal: normalized attention on the task description tokens
      - attention_to_last_tool: normalized attention on the last tool output tokens
    """

    name = "get_attention_to_goal"
    description = (
        "Extracts the attention weight that the model placed on task goal tokens "
        "and on the last tool output at a specific execution step. "
        "A low attention_to_goal score (< 0.3) suggests possible goal drift."
    )

    def analyze(
        self,
        step_id: str,
        trajectory_path: str,
        instruction_token_range: list[int] | None = None,
        **kwargs,
    ) -> ProbeResult:
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        target_step = next((s for s in steps if s.step_id == step_id), None)
        if target_step is None:
            return ProbeResult(step_id=step_id, probe_type=self.name,
                               metrics={}, error=f"step_id {step_id} not found")

        frozen_cache = os.environ.get("MIRCA_FROZEN_MI_CACHE", "").strip()
        if frozen_cache:
            try:
                from mirca.probes.frozen_probe_cache import cached_probe_metrics

                metrics = cached_probe_metrics(
                    frozen_cache,
                    model_name=self.model_name,
                    probe_type=self.name,
                    step_id=step_id,
                    trajectory_path=trajectory_path,
                )
                return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)
            except Exception as exc:
                return ProbeResult(
                    step_id=step_id,
                    probe_type=self.name,
                    metrics={},
                    error=f"required frozen direct attention cache failed: {exc}",
                )

        prompt, goal_text, last_tool_text = self._build_prompt(meta, steps, target_step)

        hook_url = self.config.get("attn_hook_server_url", "")
        hook_only = bool(self.config.get("require_direct_internal_hooks", False))
        if hook_url:
            try:
                metrics = self._run_hook_server(prompt, goal_text, last_tool_text, hook_url)
                metrics["_source"] = "direct_attention_hook"
                return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)
            except Exception as srv_exc:
                if hook_only:
                    return ProbeResult(
                        step_id=step_id,
                        probe_type=self.name,
                        metrics={},
                        error=f"required direct attention hook failed: {srv_exc}",
                    )
                logger.debug("AttentionProbe hook server failed (%s), falling back to API approx",
                             srv_exc)
        elif hook_only:
            return ProbeResult(
                step_id=step_id, probe_type=self.name, metrics={},
                error="required direct attention hook URL is not configured",
            )
        try:
            metrics = self._run_hook_via_api(prompt, goal_text, last_tool_text)
        except Exception as api_exc:
            logger.debug("AttentionProbe API call failed (%s), trying HookLLM", api_exc)
            try:
                metrics = self._run_hook(prompt, goal_text, last_tool_text,
                                         instruction_token_range)
            except (ImportError, FileNotFoundError) as hook_exc:
                logger.warning("vLLM-Hook not available (%s), returning mock attention metrics",
                               type(hook_exc).__name__)
                metrics = self._mock_metrics(target_step)

        return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)

    def _run_hook_server(
        self,
        prompt: str,
        goal_text: str,
        last_tool_text: str,
        hook_server_url: str,
    ) -> dict[str, Any]:
        """Call the running HookLLM attention server (port 8011) for real QK attention scores."""
        import urllib.request

        payload = json.dumps({
            "prompt": prompt,
            "goal_text": goal_text,
            "last_tool_text": last_tool_text,
        }).encode()
        req = urllib.request.Request(
            f"{hook_server_url.rstrip('/')}/probe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Formal Hook endpoints are localhost services.  Never let host proxy
        # variables reroute them to an HTTP/SOCKS proxy and manufacture a 502.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=120) as resp:
            result = json.loads(resp.read())
        if "error" in result:
            raise RuntimeError(f"Hook server error: {result['error']}")
        return result

    def _build_prompt(
        self, meta, steps, target_step
    ) -> tuple[str, str, str]:
        """Return (prompt, goal_text, last_tool_text) for token range computation."""
        history_steps = [s for s in steps if s.step_index < target_step.step_index]

        last_tool_text = ""
        if history_steps:
            last = history_steps[-1]
            last_tool_text = (
                f"Step {last.step_index}: {last.action_type} → {last.observation[:200]}"
            )

        history_text = "\n".join(
            f"Step {s.step_index}: {s.action_type} → {s.observation[:200]}"
            for s in history_steps[-5:]
        )

        goal_text = mi_probe_goal_excerpt(meta.task_description)
        prompt = (
            f"Task: {goal_text}\n\n"
            f"Recent history:\n{history_text}\n\n"
            f"Next action to generate:"
        )
        return prompt, goal_text, last_tool_text

    def _run_hook_via_api(
        self,
        prompt: str,
        goal_text: str,
        last_tool_text: str,
    ) -> dict[str, Any]:
        """Approximate attention via masked logprob differences using the vLLM OpenAI API.

        Computes how much the model's next-token probability changes when the goal
        or last-tool text is blanked out. A large drop = model was attending to that region.
        """
        import math
        import os

        import openai

        for _var in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            os.environ.pop(_var, None)

        base_url = self.config.get("base_url", "http://localhost:8000/v1")
        api_key = self.config.get("api_key", "local-placeholder")
        model = self.config.get("served_model_name", self.model_name.split("/")[-1])

        client = openai.OpenAI(base_url=base_url, api_key=api_key)

        def top_logprob(text: str) -> float:
            resp = client.completions.create(
                model=model, prompt=text, max_tokens=1, temperature=0.0, logprobs=1
            )
            lps = resp.choices[0].logprobs
            if lps and lps.token_logprobs:
                return lps.token_logprobs[0]
            return -10.0

        lp_full = top_logprob(prompt)

        # Replace goal/tool sections with same-length blanks to avoid shifting positions.
        goal_masked = prompt.replace(goal_text, " " * len(goal_text), 1) if goal_text in prompt else prompt
        lp_goal_masked = top_logprob(goal_masked)

        if last_tool_text and last_tool_text in prompt:
            tool_masked = prompt.replace(last_tool_text, " " * len(last_tool_text), 1)
            lp_tool_masked = top_logprob(tool_masked)
        else:
            lp_tool_masked = lp_full

        # Influence = logprob drop when region is masked; normalize via sigmoid.
        goal_influence = max(0.0, lp_full - lp_goal_masked)
        tool_influence = max(0.0, lp_full - lp_tool_masked)
        attention_to_goal = 1.0 / (1.0 + math.exp(-(goal_influence - 2.0)))
        attention_to_last_tool = 1.0 / (1.0 + math.exp(-(tool_influence - 2.0)))

        return {
            "attention_to_goal": attention_to_goal,
            "attention_to_last_tool": attention_to_last_tool,
            "_approx": True,
            "_source": "masked_output_logprob_proxy",
        }

    def _run_hook(
        self,
        prompt: str,
        goal_text: str,
        last_tool_text: str,
        explicit_goal_range: list[int] | None,
    ) -> dict[str, Any]:
        vllm_hook_pkg = str(Path(VLLM_HOOK_PATH) / "vllm_hook_plugins")
        if vllm_hook_pkg not in sys.path:
            sys.path.insert(0, vllm_hook_pkg)

        from vllm_hook_plugins import HookLLM, register_plugins
        from vllm import SamplingParams

        # Safe to call multiple times; required when not pip-installed.
        register_plugins()

        config_path = (
            Path(VLLM_HOOK_PATH) / "model_configs" / "attention_tracker"
            / f"{self.model_name.split('/')[-1]}.json"
        )
        if not config_path.exists():
            raise FileNotFoundError(
                f"No attention-tracker config for model '{self.model_name}'. "
                f"Expected: {config_path}. "
                f"Available: {[p.stem for p in config_path.parent.glob('*.json')]}"
            )

        llm = HookLLM(
            model=self.model_name,
            worker_name="probe_hook_qk",
            analyzer_name="attn_tracker",
            config_file=str(config_path),
            hook_dir=self.hook_dir,
            gpu_memory_utilization=self.config.get("gpu_memory_utilization", 0.4),
            enable_prefix_caching=False,
            enable_hook=True,
        )

        # Resolve token ranges using the actual tokenizer from HookLLM.
        if explicit_goal_range:
            goal_range = tuple(explicit_goal_range)
        else:
            goal_range = _find_token_range(llm.tokenizer, prompt, goal_text)

        last_tool_range = (
            _find_token_range(llm.tokenizer, prompt, last_tool_text)
            if last_tool_text
            else (max(0, goal_range[1]), max(0, goal_range[1]) + 10)
        )

        # Single generation captures QK tensors; both analyze() calls read the
        # same cached data on disk — no second forward pass needed.
        sampling = SamplingParams(temperature=0.0, max_tokens=1)
        llm.generate([prompt], sampling)

        # Context tokens = last 20 tokens of the prompt (the "next action" suffix).
        context_range = (-20, -1)

        stats_goal = llm.analyze(analyzer_spec={
            "input_range": (goal_range, context_range),
            "attn_func": "sum_normalize",
        })
        attention_to_goal = float((stats_goal.get("score") or [0.0])[0])

        stats_tool = llm.analyze(analyzer_spec={
            "input_range": (last_tool_range, context_range),
            "attn_func": "sum_normalize",
        })
        attention_to_last_tool = float((stats_tool.get("score") or [0.0])[0])

        return {
            "attention_to_goal": attention_to_goal,
            "attention_to_last_tool": attention_to_last_tool,
        }

    def _mock_metrics(self, step) -> dict[str, Any]:
        import hashlib
        h = int(hashlib.md5(step.step_id.encode()).hexdigest(), 16) % 100
        return {
            "attention_to_goal": h / 100.0,
            "attention_to_last_tool": ((h + 37) % 100) / 100.0,
            "_mock": True,
        }

    def _get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "step_id": {
                    "type": "string",
                    "description": "The step_id to analyze",
                },
                "trajectory_path": {
                    "type": "string",
                    "description": "Path to the trajectory JSONL file",
                },
                "instruction_token_range": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "[start, end] token indices of goal instruction tokens. "
                        "Auto-detected from tokenizer when omitted."
                    ),
                },
            },
            "required": ["step_id", "trajectory_path"],
        }


def _find_token_range(tokenizer, full_prompt: str, substring: str) -> tuple[int, int]:
    """Convert a substring's character position into approximate token indices.

    Uses the chars-per-token ratio of the full prompt to avoid special-token
    boundary issues when encoding sub-strings independently.
    """
    if not substring:
        return (0, 1)
    pos = full_prompt.find(substring)
    if pos == -1:
        return (0, 10)
    try:
        total_tokens = len(tokenizer.encode(full_prompt))
    except Exception:
        # Approximate: 4 chars ≈ 1 token
        total_tokens = max(1, len(full_prompt) // 4)
    chars_per_token = max(1.0, len(full_prompt) / total_tokens)
    start = int(pos / chars_per_token)
    end = int((pos + len(substring)) / chars_per_token)
    return (max(0, start), max(start + 1, end))
