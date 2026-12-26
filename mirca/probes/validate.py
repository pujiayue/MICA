"""Bounded retries for reads, independent of the number of Act attempts."""

import logging
from math import isfinite
from numbers import Real


def valid(metrics, name):
    def real(x):
        return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)

    def safe(x):
        if isinstance(x, dict):
            return not x.get("_mock") and not x.get("_approx") and all(map(safe, x.values()))
        if isinstance(x, (tuple, list)):
            return all(map(safe, x))
        return not isinstance(x, Real) or isinstance(x, bool) or real(x)

    if not metrics or not safe(metrics):
        return False
    if name == "get_hidden_state_norm":
        norms = metrics.get("layer_norms")
        return (
            isinstance(norms, dict)
            and bool(norms)
            and all(real(x) and x >= 0 for x in norms.values())
        )
    if name == "get_attention_to_goal":
        return all(
            real(metrics.get(k)) and 0 <= metrics[k] <= 1
            for k in ("attention_to_goal", "attention_to_last_tool")
        )
    if name.startswith("get_logits_entropy"):
        return (
            all(
                real(metrics.get(k))
                for k in ("entropy_k", "logits_entropy", "top1_prob", "top5_prob")
            )
            and metrics["entropy_k"] >= 2
            and metrics["logits_entropy"] >= -1e-8
            and 0 < metrics["top1_prob"] <= metrics["top5_prob"] <= 1 + 1e-7
        )
    return any(real(x) for x in metrics.values())


def measure(call, name, step, path):
    for attempt in range(2):
        try:
            result = call(name, step, path)
            if not result.success or not valid(result.metrics, name):
                raise ValueError(
                    getattr(result, "error", "") or "missing, mock, approximate or invalid readings"
                )
            return result
        except Exception as exc:
            logging.warning("Probe %s at %s read %d failed: %s", name, step, attempt + 1, exc)
            if attempt:
                raise RuntimeError(
                    f"MI_INFRASTRUCTURE: {name} failed twice at {step}: {exc}"
                ) from exc
