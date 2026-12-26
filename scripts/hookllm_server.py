"""
hookllm_server.py — HookLLM probe server for MIRCA real MI probes.

Loads HookLLM on a dedicated GPU and serves attention / hidden-state probe
requests via a minimal HTTP API on the given port.

Two servers are run in parallel:
  GPU 0  port 8011  →  attention probe  (probe_hook_qk worker)
  GPU 2  port 8012  →  hidden states    (probe_hidden_states worker)

Usage (invoked by scripts/start_hook_servers.sh):
  CUDA_VISIBLE_DEVICES=0 <python> hookllm_server.py --mode attention      --port 8011
  CUDA_VISIBLE_DEVICES=2 <python> hookllm_server.py --mode hidden_states  --port 8012

HTTP API:
  GET  /health        → {"status": "ok", "mode": "...", "model_loaded": true}
  POST /probe         → see handle_attention() / handle_hidden_states() below
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as _mp
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

# ── Must be before ANY other imports that touch torch/vllm ───────────────────
_mp.set_start_method("spawn", force=True)
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
for _v in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_v, None)
os.environ.setdefault("no_proxy", "localhost,127.0.0.1")
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOOK_BASE_DIR = os.environ.get(
    "MIRCA_VLLM_HOOK_PATH", str(_PROJECT_ROOT / "third_party" / "vLLM-Hook")
)
FP8_MODEL_PATH = os.environ.get(
    "MIRCA_HOOK_MODEL_PATH", str(_PROJECT_ROOT / "runtime" / "models" / "Qwen3.6-35B-A3B-FP8")
)
ATTN_CONFIG_PATH = (
    f"{HOOK_BASE_DIR}/model_configs/attention_tracker/Qwen3.6-35B-A3B.json"
)
DEFAULT_HS_LAYERS = [8, 16, 24]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [hookllm_server %(process)d] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hookllm_server")

# Module-level singletons — set in main() before serving
_llm = None
_mode: str | None = None
_model_loaded: bool = False
_model_path: str = FP8_MODEL_PATH
_model_type: str = ""
_probe_config_sha256: str = ""
_probe_layers: list[int] = []
_probe_heads: int = 0
_tensor_parallel_size: int = 1
_lock = threading.Lock()          # HookLLM is NOT thread-safe; one request at a time
_stats_lock = threading.Lock()
_stats = {"completed_requests": 0, "failed_requests": 0,
          "active_requests": 0, "waiting_requests": 0,
          "last_completed_at": None, "last_duration_s": None}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _find_token_range(tokenizer, text: str, substring: str) -> tuple[int, int]:
    """Return [start, end) token index range of `substring` within `text`."""
    if not substring or substring not in text:
        total = len(tokenizer.encode(text))
        return (0, min(5, total))
    prefix = text[: text.index(substring)]
    start = len(tokenizer.encode(prefix))
    end = start + len(tokenizer.encode(substring))
    return (start, end)


def _model_config(model_path: str) -> tuple[dict, dict]:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"model config is missing: {config_path}")
    outer = json.loads(config_path.read_text(encoding="utf-8"))
    inner = outer.get("text_config") or outer
    return outer, inner


def _auto_attention_config(model_path: str) -> tuple[str, list[int], int]:
    """Build a deterministic, model-local all-head attention configuration.

    Target checkpoints do not ship a separately trained important-head list.
    Averaging every head from every declared full-attention layer avoids
    importing head labels learned on another model while retaining direct Q/K
    evidence.  The generated file is kept outside the hook output directory,
    whose per-request cleanup removes JSON artifacts.
    """
    outer, inner = _model_config(model_path)
    num_layers = int(inner.get("num_hidden_layers") or 0)
    num_heads = int(inner.get("num_attention_heads") or 0)
    layer_types = inner.get("layer_types") or outer.get("layer_types") or []
    if num_layers <= 0 or num_heads <= 0:
        raise ValueError("model config lacks transformer layer/head counts")
    if layer_types:
        if len(layer_types) != num_layers:
            raise ValueError("model layer_types length does not match num_hidden_layers")
        layers = [index for index, kind in enumerate(layer_types) if kind == "full_attention"]
    else:
        layers = list(range(num_layers))
    if not layers:
        raise ValueError("model exposes no full-attention layers")
    payload = {
        "model_info": {
            "provider": "mirca-direct-qk",
            "model_id": str(Path(model_path).resolve()),
            "model_type": outer.get("model_type"),
            "selection": "all_heads_of_declared_full_attention_layers",
        },
        "params": {
            "temperature": 0.0,
            "max_output_tokens": 1,
            "important_heads": [[layer, head] for layer in layers for head in range(num_heads)],
        },
        "hookq": {"hookq_mode": "last_token"},
    }
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(payload, handle, sort_keys=True)
    handle.close()
    return handle.name, layers, len(payload["params"]["important_heads"])


def _parse_layers(raw: str, num_layers: int) -> list[int]:
    layers = sorted({int(value) for value in raw.split(",") if value.strip()})
    if not layers or layers[0] < 1 or layers[-1] > num_layers:
        raise ValueError(
            f"hidden-state layers must be within 1..{num_layers}: {layers}"
        )
    return layers


# ---------------------------------------------------------------------------
# Probe handlers
# ---------------------------------------------------------------------------

def handle_attention(data: dict) -> dict:
    """
    Input JSON:
      { "prompt": "...", "goal_text": "...", "last_tool_text": "..." }
    Output JSON:
      { "attention_to_goal": float, "attention_to_last_tool": float }
    """
    from vllm import SamplingParams

    prompt = data["prompt"]
    goal_text = data.get("goal_text", "")
    last_tool_text = data.get("last_tool_text", "")

    sampling = SamplingParams(temperature=0.0, max_tokens=1)
    _llm.generate([prompt], sampling)

    goal_range = (
        _find_token_range(_llm.tokenizer, prompt, goal_text)
        if goal_text else (0, 5)
    )
    tool_range = (
        _find_token_range(_llm.tokenizer, prompt, last_tool_text)
        if last_tool_text and last_tool_text in prompt
        else (goal_range[1], goal_range[1] + 5)
    )
    context_range = (-20, -1)

    # Both reductions use the SAME request-local tensors and the original
    # scoring function. Do not cache across requests: another case may use
    # this shared service immediately afterwards.
    stats_goal, stats_tool = attention_range_scores(
        _llm.analyzer, goal_range, tool_range, context_range)

    return {
        "attention_to_goal":      float((stats_goal.get("score") or [0.0])[0]),
        "attention_to_last_tool": float((stats_tool.get("score") or [0.0])[0]),
        "_source": "direct_attention_hook",
    }


def attention_range_scores(analyzer, goal_range, tool_range, context_range):
    weights = analyzer.compute_attention_from_qk(os.environ.get("VLLM_RUN_ID"))
    return tuple({"score": analyzer.attn2score(weights, (span, context_range), "sum_normalize")}
                 for span in (goal_range, tool_range))


def handle_hidden_states(data: dict) -> dict:
    """
    Input JSON:
      { "prompt": "...", "layers": [0, 8, 16, 24, 31]  (optional) }
    Output JSON:
      { "layer_norms": { "0": float, "8": float, ... } }
    """
    from vllm import SamplingParams

    prompt = data["prompt"]
    sampling = SamplingParams(temperature=0.0, max_tokens=1)
    _llm.generate([prompt], sampling)
    stats = _llm.analyze(analyzer_spec={"reduce": "norm"})

    layer_norms: dict[str, float] = {}
    for layer_name, norms in stats.get("hidden_states", {}).items():
        try:
            layer_idx = int(layer_name.split(".")[-1])
            layer_norms[str(layer_idx)] = float(norms[0])
        except (ValueError, IndexError):
            pass

    if not layer_norms:
        raise RuntimeError("hidden-state hook returned no layer tensors")
    return {
        "layer_norms": layer_norms,
        "_layer_indexing": "module_zero_based",
        "_source": "direct_hidden_state_hook",
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class ProbeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # route access log through our logger
        logger.debug("HTTP %s", fmt % args)

    def do_GET(self):
        if self.path == "/health":
            probe_kind = "attention" if _mode == "attention" else "hidden_state"
            with _stats_lock:
                stats = dict(_stats)
            self._respond(200, {
                "status": "ok",
                "mode": _mode,
                "model_loaded": _model_loaded,
                "service": "mirca-real-mi-hook",
                "evidence": "direct_model_internal",
                "probe": probe_kind,
                "model": _model_path,
                "model_type": _model_type,
                "probe_config_sha256": _probe_config_sha256,
                "probe_layers": _probe_layers,
                "probe_heads": _probe_heads,
                "tensor_parallel_size": _tensor_parallel_size,
                "request_stats": stats,
            })
        else:
            self._respond(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/probe":
            self._respond(404, {"error": "not found"})
            return
        if not _model_loaded:
            self._respond(503, {"error": "model not loaded yet"})
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._respond(400, {"error": "invalid JSON body"})
            return

        queued_at = time.monotonic()
        with _stats_lock:
            _stats["waiting_requests"] += 1
        with _lock:
            started = time.monotonic()
            with _stats_lock:
                _stats["waiting_requests"] -= 1
                _stats["active_requests"] += 1
            status = 500
            try:
                if _mode == "attention":
                    result = handle_attention(data)
                else:
                    result = handle_hidden_states(data)
            except Exception as exc:
                logger.exception("Probe failed")
                status, result = 500, {"error": str(exc)}
            else:
                status = 200
            finally:
                duration = time.monotonic() - started
                with _stats_lock:
                    _stats["active_requests"] -= 1
                    _stats["completed_requests" if status == 200
                           else "failed_requests"] += 1
                    _stats["last_completed_at"] = time.time()
                    _stats["last_duration_s"] = duration
                logger.info("probe_request mode=%s status=%s wait_s=%.4f duration_s=%.4f",
                            _mode, status, started - queued_at, duration)
            self._respond(status, result)

    def _respond(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global _llm, _mode, _model_loaded, _model_path, _model_type
    global _probe_config_sha256, _probe_layers, _probe_heads, _tensor_parallel_size

    ap = argparse.ArgumentParser(description="HookLLM probe HTTP server for MIRCA")
    ap.add_argument("--mode", choices=["attention", "hidden_states"], required=True,
                    help="Which probe worker to load")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--model-path", default=FP8_MODEL_PATH,
                    help="Path to (FP8) model weights")
    ap.add_argument(
        "--attention-config",
        default="auto",
        help=("Attention-tracker JSON. 'auto' selects every head from every "
              "full-attention layer declared by the target checkpoint."),
    )
    ap.add_argument(
        "--hidden-layers",
        default=",".join(str(value) for value in DEFAULT_HS_LAYERS),
        help="Comma-separated 1-based transformer blocks for hidden-state hooks.",
    )
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.75,
                    help="vLLM gpu_memory_utilization (default 0.75 → 36GB on 48GB GPU)")
    ap.add_argument("--max-model-len", type=int, default=4096,
                    help="Maximum context length (keep small to save KV-cache memory)")
    ap.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of visible GPUs used by the HookLLM model replica.",
    )
    ap.add_argument(
        "--hook-dir",
        default="",
        help=("Lane-local directory for transient hook artifacts. Empty keeps "
              "the legacy /tmp/mirca_hooks_<mode> location."),
    )
    args = ap.parse_args()
    if args.tensor_parallel_size < 1:
        raise ValueError("--tensor-parallel-size must be positive")

    _mode = args.mode
    _tensor_parallel_size = args.tensor_parallel_size
    _model_path = str(Path(args.model_path).resolve())
    outer_config, inner_config = _model_config(_model_path)
    _model_type = str(outer_config.get("model_type") or "")
    num_layers = int(inner_config.get("num_hidden_layers") or 0)
    if num_layers < max(DEFAULT_HS_LAYERS):
        raise ValueError(
            f"formal hidden-state blocks {DEFAULT_HS_LAYERS} are unavailable "
            f"for {_model_type} with {num_layers} layers"
        )

    # Add vllm_hook_plugins to sys.path (no pip install needed)
    hook_pkg = os.path.join(HOOK_BASE_DIR, "vllm_hook_plugins")
    if hook_pkg not in sys.path:
        sys.path.insert(0, hook_pkg)

    from vllm_hook_plugins import HookLLM, register_plugins
    register_plugins()  # populates PluginRegistry (bypasses entry_points)

    hook_dir = str(Path(args.hook_dir).resolve()) if args.hook_dir else f"/tmp/mirca_hooks_{args.mode}"
    os.makedirs(hook_dir, exist_ok=True)
    os.environ["VLLM_HOOK_DIR"]  = hook_dir
    os.environ["VLLM_HOOK_FLAG"] = os.path.join(hook_dir, "EXTRACT.flag")
    os.environ["VLLM_RUN_ID"]    = os.path.join(hook_dir, "RUN_ID.txt")

    if args.mode == "attention":
        worker_name   = "probe_hook_qk"
        analyzer_name = "attn_tracker"
        if args.attention_config == "auto":
            config_file, _probe_layers, _probe_heads = _auto_attention_config(
                _model_path
            )
        else:
            config_file = str(Path(args.attention_config).resolve())
            config_payload = json.loads(Path(config_file).read_text(encoding="utf-8"))
            heads = config_payload.get("params", {}).get("important_heads") or []
            _probe_layers = sorted({int(value[0]) for value in heads})
            _probe_heads = len(heads)
    else:
        worker_name   = "probe_hidden_states"
        analyzer_name = "hidden_states"
        _probe_layers = _parse_layers(args.hidden_layers, num_layers)
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump({
            "hidden_states": {"layers": _probe_layers, "mode": "last_token"},
        }, tmp)
        tmp.close()
        config_file = tmp.name
    _probe_config_sha256 = hashlib.sha256(Path(config_file).read_bytes()).hexdigest()

    logger.info("Loading %s  [mode=%s  gpu_mem=%.2f  max_len=%d  tp=%d]",
                args.model_path, args.mode, args.gpu_memory_utilization,
                args.max_model_len, args.tensor_parallel_size)

    _llm = HookLLM(
        model=_model_path,
        worker_name=worker_name,
        analyzer_name=analyzer_name,
        config_file=config_file,
        hook_dir=hook_dir,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=False,
        enable_hook=True,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
    )
    _model_loaded = True
    logger.info("Model loaded. Serving on port %d — POST /probe  GET /health", args.port)

    # Health requests must not queue behind expensive probes. The model lock
    # still serializes all generate/analyze/cleanup operations across cases.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ProbeHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
