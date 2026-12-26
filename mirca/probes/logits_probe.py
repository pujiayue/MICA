"""Logits entropy probe: measures generation uncertainty at a trajectory step."""

from typing import Any

import numpy as np

from mirca.probes.base_probe import BaseProbe, ProbeResult
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.utils.logging import get_logger

logger = get_logger("mirca.probes.logits")


class LogitsEntropyProbe(BaseProbe):
    """
    Computes Shannon entropy of the output token distribution at a specific step.

    High normalized entropy suggests the model was uncertain about what to generate.
    Uses vLLM's native logprobs (currently top-20) from a single generate() call — no
    hidden-state hook artifacts needed.
    """

    name = "get_logits_entropy"
    description = (
        "Computes the uncertainty of the model's generation at a specific step. "
        "Reports raw and top-k-normalized entropy for uncertainty gating."
    )

    def analyze(self, step_id: str, trajectory_path: str, **kwargs) -> ProbeResult:
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        target_step = next((s for s in steps if s.step_id == step_id), None)
        if target_step is None:
            return ProbeResult(step_id=step_id, probe_type=self.name,
                               metrics={}, error=f"step_id {step_id} not found")

        prompt = self._build_prompt(meta, steps, target_step)

        try:
            metrics = self._run_hook(prompt)
        except Exception as exc:
            return ProbeResult(step_id=step_id, probe_type=self.name, metrics={}, error=str(exc))

        return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)

    def _build_prompt(self, meta, steps, target_step) -> str:
        history_steps = [s for s in steps if s.step_index < target_step.step_index]
        history_text = "\n".join(
            f"[{s.action_type}] {s.action_content[:100]}"
            for s in history_steps[-3:]
        )
        return f"Task: {meta.task_description}\n{history_text}\nNext:"

    def _run_hook(self, prompt: str) -> dict[str, Any]:
        # Use the already-running vLLM OpenAI-compatible API (no extra GPU needed).
        # vLLM supports logprobs on the /v1/completions endpoint.
        import os
        import openai

        # Strip SOCKS proxy vars that break httpx inside openai SDK.
        for _var in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            os.environ.pop(_var, None)

        base_url = self.config.get("base_url", "http://localhost:8000/v1")
        api_key = self.config.get("api_key", "local-placeholder")
        model = self.config.get("served_model_name", self.model_name.split("/")[-1])

        client = openai.OpenAI(base_url=base_url, api_key=api_key)
        resp = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=1,
            temperature=0.0,
            logprobs=20,
        )

        choice = resp.choices[0]
        top_lp = choice.logprobs.top_logprobs[0] if (choice.logprobs and choice.logprobs.top_logprobs) else {}
        if top_lp and len(top_lp) >= 2 and all(np.isfinite(v) and v <= 1e-6 for v in top_lp.values()):
            log_vals = list(top_lp.values())
            probs = np.exp(np.array(log_vals) - max(log_vals))
            probs = probs / probs.sum()
            entropy = float(-np.sum(probs * np.log(probs + 1e-10)))
            sorted_probs = np.sort(probs)[::-1]
            top1_prob = float(sorted_probs[0])
            top2_prob = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
            top1_top2_margin = top1_prob - top2_prob
            top5_prob = float(sorted_probs[:5].sum())
        else:
            raise ValueError("missing or invalid token log probabilities")

        return {
            "logits_entropy": entropy,
            "top1_prob": top1_prob,
            "top1_top2_margin": top1_top2_margin,
            "top5_prob": top5_prob,
            "entropy_k": len(top_lp),
            "entropy_norm": entropy / np.log(len(top_lp)) if len(top_lp) > 1 else 0.0,
            "_source": "served_model_topk_logprobs",
        }

    def _mock_metrics(self, step) -> dict[str, Any]:
        import hashlib
        h = int(hashlib.md5(step.step_id.encode()).hexdigest(), 16) % 100
        entropy = 1.0 + (h / 25.0)
        return {
            "logits_entropy": entropy,
            "top1_prob": max(0.05, 0.9 - entropy / 10),
            "top1_top2_margin": max(0.01, 0.45 - entropy / 12),
            "top5_prob": min(0.99, 0.95 - entropy / 20),
            "entropy_k": 20,
            "entropy_norm": min(1.0, entropy / np.log(20)),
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
            },
            "required": ["step_id", "trajectory_path"],
        }
