"""
GPU integration test: validates that HookLLM + AttentionProbe._run_hook() works end-to-end.

Run with a vLLM-capable Python environment (not the base project environment):
    "$MICA_VLLM_PYTHON" tests/validate_hook_gpu.py

The script uses Qwen/Qwen2-1.5B-Instruct (smallest model with an existing
attention-tracker config) so it fits on a single A6000 with gpu_memory_utilization=0.4.
"""

import sys
import os
import multiprocessing as mp
import tempfile
from pathlib import Path

mp.set_start_method("spawn", force=True)
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

VLLM_HOOK_PATH = os.environ.get(
    "MICA_VLLM_HOOK_PATH",
    str(Path(__file__).resolve().parents[1] / "third_party/vLLM-Hook"),
)
VLLM_HOOK_PKG = str(Path(VLLM_HOOK_PATH) / "vllm_hook_plugins")

# ── add vllm_hook_plugins to path (works with or without pip install) ──
if VLLM_HOOK_PKG not in sys.path:
    sys.path.insert(0, VLLM_HOOK_PKG)

# ── also add mica_project/src so we can import mica.* ──
MICA_SRC = str(Path(__file__).parent.parent)
if MICA_SRC not in sys.path:
    sys.path.insert(0, MICA_SRC)

from vllm_hook_plugins import HookLLM, register_plugins  # noqa: E402
register_plugins()

MODEL = "Qwen/Qwen2-1.5B-Instruct"
CONFIG_PATH = (
    Path(VLLM_HOOK_PATH) / "model_configs" / "attention_tracker"
    / f"{MODEL.split('/')[-1]}.json"
)

PROMPT = (
    "Task: Fix the bug in utils.py where sort() is called on a dict.\n\n"
    "Recent history:\nStep 1: FileReadAction → read utils.py\n\n"
    "Next action to generate:"
)
TOKEN_RANGE = [0, 20]  # token indices covering "Task: Fix the bug..."


def run_hook_llm(hook_dir: str) -> dict:
    from vllm import SamplingParams

    print(f"[validate] Loading HookLLM with model={MODEL}")
    llm = HookLLM(
        model=MODEL,
        worker_name="probe_hook_qk",
        analyzer_name="attn_tracker",
        config_file=str(CONFIG_PATH),
        download_dir=hook_dir,
        gpu_memory_utilization=0.4,
        enable_prefix_caching=False,
        enable_hook=True,
        enforce_eager=True,
        trust_remote_code=True,
        max_model_len=512,
    )
    print("[validate] Model loaded. Running generate()...")
    sampling = SamplingParams(temperature=0.0, max_tokens=1)
    llm.generate([PROMPT], sampling)

    print("[validate] Running analyze()...")
    stats = llm.analyze(analyzer_spec={
        "input_range": (tuple(TOKEN_RANGE), (-10, -1)),
        "attn_func": "sum_normalize",
    })
    return stats


def main():
    print("=" * 60)
    print("vLLM-Hook GPU Validation: AttentionProbe._run_hook()")
    print("=" * 60)

    # ── pre-flight checks ──
    assert CONFIG_PATH.exists(), f"Config missing: {CONFIG_PATH}"
    print(f"[ok] Config found: {CONFIG_PATH}")

    try:
        import torch
        gpu_count = torch.cuda.device_count()
        assert gpu_count > 0, "No CUDA GPU detected"
        print(f"[ok] CUDA GPUs available: {gpu_count}")
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            print(f"     GPU {i}: {props.name}  free={free/1e9:.1f}GB / {total/1e9:.1f}GB")
    except Exception as e:
        print(f"[FAIL] GPU check failed: {e}")
        sys.exit(1)

    from vllm_hook_plugins.registry import PluginRegistry
    registered = PluginRegistry.list()
    assert "probe_hook_qk" in registered["workers"], "probe_hook_qk not registered"
    assert "attn_tracker" in registered["analyzers"], "attn_tracker not registered"
    print(f"[ok] Plugin registry: {registered}")

    # ── run actual hook ──
    with tempfile.TemporaryDirectory() as hook_dir:
        try:
            stats = run_hook_llm(hook_dir)
        except Exception as e:
            print(f"\n[FAIL] _run_hook() raised: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # ── validate output ──
    print(f"\n[validate] analyzer returned: {stats}")
    assert isinstance(stats, dict), f"Expected dict, got {type(stats)}"
    assert "score" in stats, f"'score' key missing from stats: {stats}"
    score = stats["score"]
    assert isinstance(score, list) and len(score) >= 1, f"Bad score shape: {score}"
    attention_to_goal = float(score[0])
    assert 0.0 <= attention_to_goal <= 1.0, f"Score out of [0,1]: {attention_to_goal}"

    print("\n" + "=" * 60)
    print(f"[PASS] attention_to_goal = {attention_to_goal:.4f}")
    print("HookLLM + AttentionProbe._run_hook() verified on real GPU.")
    print("=" * 60)


if __name__ == "__main__":
    main()
