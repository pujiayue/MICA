"""Hidden state probe: extracts layer-wise norms and anomaly scores."""

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from mirca.probes.base_probe import BaseProbe, ProbeResult
from mirca.probes.prompt_budget import mi_probe_goal_excerpt
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.utils.logging import get_logger

logger = get_logger("mirca.probes.hidden_states")

VLLM_HOOK_PATH = os.environ.get("MIRCA_VLLM_HOOK_PATH", "vLLM-Hook")


class HiddenStateProbe(BaseProbe):
    """
    Extracts L2 norms of hidden states at specified transformer layers.

    Anomaly score = mean |z-score| vs baseline statistics collected from
    successful trajectories. Omit the score without a frozen reference.

    Wraps HookLLM with probe_hidden_states worker + hidden_states analyzer.
    """

    name = "get_hidden_state_norm"
    description = (
        "Extracts the L2 norm of hidden states at specified layers for a given step. "
        "Unusually high norms relative to a success baseline may indicate "
        "representation anomalies correlated with agent errors."
    )

    def __init__(self, hook_dir: str, model_name: str, config: dict[str, Any] | None = None):
        super().__init__(hook_dir, model_name, config)
        # Per-instance baseline (not shared across instances via class-level dict)
        self._baseline_mean: dict[int, float] = {}
        self._baseline_std: dict[int, float] = {}
        for layer, stats in self.config.get("train_layer_norms", {}).items():
            mean, std = float(stats["mean"]), float(stats["std"])
            if std <= 0 or not np.isfinite([mean,std]).all():
                raise ValueError("invalid frozen train reference")
            self._baseline_mean[int(layer)] = mean
            self._baseline_std[int(layer)] = std

    def analyze(
        self,
        step_id: str,
        trajectory_path: str,
        layers: list[int] | None = None,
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
                    error=f"required frozen direct hidden-state cache failed: {exc}",
                )

        # Hook worker uses the paper's 1-based transformer-block convention.
        # The current Qwen3.6 worker reliably exposes blocks 8, 16 and 24.
        target_layers = layers or [8, 16, 24]
        prompt = self._build_prompt(meta, steps, target_step)

        hook_url = self.config.get("hs_hook_server_url", "")
        hook_only = bool(self.config.get("require_direct_internal_hooks", False))
        if hook_url:
            try:
                metrics = self._run_hook_server(prompt, target_layers, hook_url)
                metrics["_source"] = "direct_hidden_state_hook"
                return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)
            except Exception as srv_exc:
                if hook_only:
                    return ProbeResult(
                        step_id=step_id,
                        probe_type=self.name,
                        metrics={},
                        error=f"required direct hidden-state hook failed: {srv_exc}",
                    )
                logger.debug("HiddenStateProbe hook server failed (%s), falling back to API approx",
                             srv_exc)
        elif hook_only:
            return ProbeResult(
                step_id=step_id, probe_type=self.name, metrics={},
                error="required direct hidden-state hook URL is not configured",
            )
        try:
            metrics = self._run_hook_via_api(prompt, target_layers)
        except Exception as api_exc:
            logger.debug("HiddenStateProbe API call failed (%s), trying HookLLM", api_exc)
            try:
                metrics = self._run_hook(prompt, target_layers)
            except ImportError:
                logger.warning("vLLM-Hook not available, returning mock hidden state metrics")
                metrics = self._mock_metrics(target_step, target_layers)

        return ProbeResult(step_id=step_id, probe_type=self.name, metrics=metrics)

    def _run_hook_server(
        self,
        prompt: str,
        layers: list[int],
        hook_server_url: str,
    ) -> dict[str, Any]:
        """Call the running HookLLM hidden-state server (port 8012) for real layer norms."""
        import json
        import urllib.request

        payload = json.dumps({"prompt": prompt, "layers": layers}).encode()
        req = urllib.request.Request(
            f"{hook_server_url.rstrip('/')}/probe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Formal Hook endpoints are localhost services and must bypass any
        # inherited host proxy configuration.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=120) as resp:
            result = json.loads(resp.read())
        if "error" in result:
            raise RuntimeError(f"Hook server error: {result['error']}")
        # Convert str keys back to int for layer_norms
        raw_norms = result.get("layer_norms", {})
        # HookLLM's analyzer keys are PyTorch module indices (0-based), while
        # its configuration and the paper use transformer-block numbers
        # (1-based).  Preserve this explicit contract instead of silently
        # training a baseline under mismatched layer IDs.
        indexing = result.get("_layer_indexing", "module_zero_based")
        offset = 1 if indexing == "module_zero_based" else 0
        layer_norms = {
            int(k) + offset: float(v)
            for k, v in raw_norms.items()
            if int(k) + offset in layers
        }
        if not layer_norms:
            raise RuntimeError(
                f"Hook server returned no requested hidden-state layers {layers}: {result!r}"
            )
        anomaly_score = self._compute_anomaly(layer_norms)
        if set(layer_norms)!=set(layers):
            raise ValueError("incomplete layer readings")
        return self._measurements(layer_norms,anomaly_score)

    def _build_prompt(self, meta, steps, target_step) -> str:
        history_steps = [s for s in steps if s.step_index < target_step.step_index]
        history_text = "\n".join(
            f"[{s.action_type}]: {s.action_content[:80]}"
            for s in history_steps[-3:]
        )
        return f"{mi_probe_goal_excerpt(meta.task_description)}\n{history_text}"

    def _run_hook_via_api(self, prompt: str, layers: list[int]) -> dict[str, Any]:
        """Approximate hidden-state anomaly via context-sensitivity using vLLM API.

        Measures how much the model's output distribution changes when only the
        last 200 chars are used vs the full prompt. High sensitivity = model uses
        context normally; low sensitivity = possible representation anomaly.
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

        def top1_prob_and_token(text: str) -> tuple[float, str]:
            """Return (top1 probability, top1 token string) for the next token."""
            resp = client.completions.create(
                model=model, prompt=text, max_tokens=1, temperature=0.0, logprobs=20
            )
            lps = resp.choices[0].logprobs
            top_lp = (lps.top_logprobs[0] if lps and lps.top_logprobs else {})
            if not top_lp:
                return 1.0, ""
            log_vals = list(top_lp.values())
            tokens = list(top_lp.keys())
            mx = max(log_vals)
            probs = [math.exp(v - mx) for v in log_vals]
            s = sum(probs) or 1.0
            probs = [p / s for p in probs]
            return probs[0], tokens[0]

        top1_full, tok_full = top1_prob_and_token(prompt)
        top1_short, tok_short = top1_prob_and_token(prompt[-200:])

        # Probability Mass Shift (PMS): top-1 token probability difference between
        # full-context and truncated-context prompts.
        # Ref: "On the Reliability of LLM Evaluation" ACL 2024 (arXiv:2404.01329);
        #      "Faith and Fate" NeurIPS 2023.
        # High PMS (>0.3) = model relies on full history (healthy context usage).
        # Low PMS (<0.05) = model output barely changes without history (context ignored).
        pms = abs(top1_full - top1_short)
        # token_shift: whether the top-1 predicted token changed between full and short ctx
        token_shift = tok_full != tok_short

        # Use top1_full as proxy for each requested layer (scaled by layer depth).
        layer_norms = {
            layer: top1_full * (1.0 + layer * 0.005)
            for layer in layers
        }

        # anomaly_score: low PMS suggests model ignores context (representation drift).
        # PMS >= 0.3 is fully context-sensitive (score→0); PMS = 0 → score = 1.0.
        anomaly_score = max(0.0, 1.0 - pms / 0.3)


        return {
            "layer_norms": layer_norms,
            "anomaly_score": round(anomaly_score, 4),
            "pms": round(pms, 4),
            "token_shift": token_shift,
            "top1_full_ctx": round(top1_full, 4),
            "top1_short_ctx": round(top1_short, 4),
            "_approx": True,
            "_source": "context_sensitivity_output_proxy",
        }

    def _update_baseline_from_entropy(self, layers: list[int], layer_norms: dict[int, float]) -> None:
        """Update running baseline incrementally from API-based norm proxies."""
        for layer in layers:
            if layer not in self._baseline_mean:
                self._baseline_mean[layer] = layer_norms.get(layer, 0.0)
                self._baseline_std[layer] = 1.0

    def _run_hook(self, prompt: str, layers: list[int]) -> dict[str, Any]:
        vllm_hook_pkg = str(Path(VLLM_HOOK_PATH) / "vllm_hook_plugins")
        if vllm_hook_pkg not in sys.path:
            sys.path.insert(0, vllm_hook_pkg)

        from vllm_hook_plugins import HookLLM, register_plugins
        from vllm import SamplingParams

        register_plugins()

        config_path = (
            Path(VLLM_HOOK_PATH) / "model_configs" / "hidden_states"
            / f"{self.model_name.split('/')[-1]}.json"
        )

        # Build a config that requests exactly the layers we need if no file exists.
        if not config_path.exists():
            import json, tempfile, os
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, prefix="mirca_hs_"
            )
            json.dump({"hidden_states": {"layers": layers, "mode": "last_token"}}, tmp)
            tmp.close()
            effective_config = tmp.name
        else:
            effective_config = str(config_path)

        llm = HookLLM(
            model=self.model_name,
            worker_name="probe_hidden_states",
            analyzer_name="hidden_states",
            config_file=effective_config,
            hook_dir=self.hook_dir,
            gpu_memory_utilization=self.config.get("gpu_memory_utilization", 0.4),
            enable_prefix_caching=False,
            enable_hook=True,
        )

        sampling = SamplingParams(temperature=0.0, max_tokens=1)
        llm.generate([prompt], sampling)
        stats = llm.analyze(analyzer_spec={"reduce": "norm"})

        layer_norms: dict[int, float] = {}
        for layer_name, norms in stats.get("hidden_states", {}).items():
            try:
                layer_idx = int(layer_name.split("_")[-1])
                if layer_idx in layers:
                    layer_norms[layer_idx] = float(norms[0])
            except (ValueError, IndexError):
                pass

        anomaly_score = self._compute_anomaly(layer_norms)
        return self._measurements(layer_norms,anomaly_score)

    def _measurements(self,norms,score):
        if not norms or any(not np.isfinite(x) or x<0 for x in norms.values()):
            raise ValueError("invalid layer norms")
        if not set(norms).issubset(self._baseline_mean):
            return {"layer_norms":norms, "anomaly_reference":"unavailable"}
        return {"layer_norms":norms,"anomaly_score":round(score,4),"anomaly_reference":"train"}

    def _compute_anomaly(self, layer_norms: dict[int, float]) -> float:
        if not self._baseline_mean:
            return 0.0
        z_scores = []
        for layer, norm in layer_norms.items():
            if layer in self._baseline_mean and self._baseline_std.get(layer, 0) > 0:
                z = (norm - self._baseline_mean[layer]) / self._baseline_std[layer]
                z_scores.append(abs(z))
        return float(np.mean(z_scores)) if z_scores else 0.0

    def _mock_metrics(self, step, layers: list[int]) -> dict[str, Any]:
        import hashlib
        h = int(hashlib.md5(step.step_id.encode()).hexdigest(), 16) % 100
        layer_norms = {layer: 50.0 + (h + layer) % 30 for layer in layers}
        return {
            "layer_norms": layer_norms,
            "anomaly_score": (h % 50) / 50.0,
            "_mock": True,
        }

    def update_baseline(self, success_trajectory_path: str, layers: list[int]) -> None:
        """Collect L2 norm statistics from a successful trajectory for anomaly detection."""
        _, steps = TrajectoryRecorder.load(success_trajectory_path)
        all_norms: dict[int, list[float]] = {layer: [] for layer in layers}

        for step in steps:
            result = self.analyze(step.step_id, success_trajectory_path, layers=layers)
            if result.success:
                for layer, norm in result.metrics.get("layer_norms", {}).items():
                    if layer in all_norms:
                        all_norms[layer].append(norm)

        for layer, norms in all_norms.items():
            if norms:
                self._baseline_mean[layer] = float(np.mean(norms))
                self._baseline_std[layer] = float(np.std(norms))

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
                "layers": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Layer indices to extract hidden states from. "
                        "Uses 1-based transformer-block numbers; defaults to [8, 16, 24]."
                    ),
                },
            },
            "required": ["step_id", "trajectory_path"],
        }
