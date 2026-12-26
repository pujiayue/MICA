"""
API-based logits entropy probe: calls the running vLLM server via HTTP.

Unlike LogitsEntropyProbe which loads vLLM locally, this probe calls the
already-running vLLM server on port 8000 — no GPU memory conflict.
"""

from __future__ import annotations

import math
from typing import Any

import requests

from mirca.probes.base_probe import BaseProbe, ProbeResult
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.utils.logging import get_logger

logger = get_logger("mirca.probes.logits_api")


class LogitsProbeViaAPI(BaseProbe):
    """
    Computes Shannon entropy of token-distribution at a trajectory step by
    calling the vLLM /v1/completions endpoint with logprobs=20.

    Metrics returned:
      logits_entropy      Shannon entropy (nats); high (>3.0) = uncertain
      top1_prob           probability of the most likely next token
      top3_prob           cumulative probability of top-3 tokens
      top5_prob           cumulative probability of top-5 tokens
      top10_prob          cumulative probability of top-10 tokens
      tvc_pattern         Top-k Vocab Concentration pattern: "locked" (top1≥0.75,
                          potential hallucination) / "diffuse" (top10<0.5, genuine
                          uncertainty) / "normal" (healthy mid-range).
                          Ref: arXiv:2401.08044 (ICLR 2025)
      _via_api            True — probe used HTTP API, not local GPU
    """

    name = "get_logits_entropy_api"
    description = (
        "Computes model generation uncertainty at a specific step by querying the "
        "running vLLM server. High entropy (> 3.0) indicates the model was uncertain "
        "about the next action to take."
    )

    def __init__(
        self,
        hook_dir: str,
        model_name: str,
        config: dict[str, Any] | None = None,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "local-placeholder",
        timeout: int = 30,
    ):
        super().__init__(hook_dir, model_name, config)
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def analyze(self, step_id: str, trajectory_path: str, **kwargs) -> ProbeResult:
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        target_step = next((s for s in steps if s.step_id == step_id), None)
        if target_step is None:
            return ProbeResult(
                step_id=step_id, probe_type=self.name,
                metrics={}, error=f"step_id {step_id} not found in {trajectory_path}",
            )

        prompt = self._build_prompt(meta, steps, target_step)

        try:
            metrics = self._call_api(prompt)
        except Exception as exc:
            logger.warning("LogitsProbeViaAPI failed (%s); using mock fallback", exc)
            metrics = self._mock_metrics(target_step)

        return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)

    # ── internal helpers ──────────────────────────────────────────────────────

    def _build_prompt(self, meta, steps, target_step) -> str:
        history = [s for s in steps if s.step_index < target_step.step_index]
        history_text = "\n".join(
            f"[{s.action_type}] {s.action_content[:120]}"
            for s in history[-4:]
        )
        return (
            f"/no_think\nTask: {meta.task_description[:300]}\n\n"
            f"Recent steps:\n{history_text}\n\nNext action:"
        )

    def _call_api(self, prompt: str) -> dict[str, Any]:
        url = f"{self._base_url}/completions"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        resp = requests.post(url, json=payload, headers=headers, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        logprobs_data = (
            data.get("choices", [{}])[0]
            .get("logprobs", {})
        )
        top_logprobs = logprobs_data.get("top_logprobs", [{}])[0] if logprobs_data else {}

        if top_logprobs:
            log_probs = list(top_logprobs.values())
            probs = [math.exp(lp) for lp in log_probs]
            total = sum(probs) or 1.0
            probs = [p / total for p in probs]
            entropy = -sum(p * math.log(p + 1e-12) for p in probs)
            top1_prob = probs[0] if probs else 1.0
            top3_prob = sum(probs[:3])
            top5_prob = sum(probs[:5])
            top10_prob = sum(probs[:10])
        else:
            entropy, top1_prob, top3_prob, top5_prob, top10_prob = 0.0, 1.0, 1.0, 1.0, 1.0

        # Top-k Vocab Concentration (TVC) pattern classification.
        # Ref: "Predicting LLM Confidence via Entropy Decomposition" ICLR 2025 (arXiv:2401.08044)
        # "locked":  high top1 confidence, model is committed to one token (potential hallucination)
        # "diffuse": top10 < 0.5, probability mass scattered, model is genuinely uncertain
        # "normal":  healthy mid-range uncertainty
        if top1_prob >= 0.75:
            tvc_pattern = "locked"
        elif top10_prob < 0.5:
            tvc_pattern = "diffuse"
        else:
            tvc_pattern = "normal"

        return {
            "logits_entropy": round(entropy, 4),
            "top1_prob": round(top1_prob, 4),
            "top3_prob": round(top3_prob, 4),
            "top5_prob": round(top5_prob, 4),
            "top10_prob": round(top10_prob, 4),
            "tvc_pattern": tvc_pattern,
            "_via_api": True,
        }

    def _mock_metrics(self, step) -> dict[str, Any]:
        import hashlib
        h = int(hashlib.md5(step.step_id.encode()).hexdigest(), 16) % 100
        entropy = 1.0 + (h / 25.0)
        top1 = round(max(0.05, 0.9 - entropy / 10), 4)
        top3 = round(min(0.99, top1 + 0.15), 4)
        top5 = round(min(0.99, top1 + 0.25), 4)
        top10 = round(min(0.99, top1 + 0.40), 4)
        tvc_pattern = "locked" if top1 >= 0.75 else ("diffuse" if top10 < 0.5 else "normal")
        return {
            "logits_entropy": round(entropy, 4),
            "top1_prob": top1,
            "top3_prob": top3,
            "top5_prob": top5,
            "top10_prob": top10,
            "tvc_pattern": tvc_pattern,
            "_via_api": False,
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
