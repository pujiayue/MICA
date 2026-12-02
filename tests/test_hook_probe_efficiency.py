"""Engineering checks: unchanged scores, request isolation, live health."""
import importlib.util
from pathlib import Path
import threading
import urllib.request
import json
import sys
import pytest


def load_server():
    spec = importlib.util.spec_from_file_location(
        "probe_server_under_test", Path(__file__).parents[1] / "scripts/hookllm_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_attention_single_compute_and_no_cross_request_cache():
    module = load_server()
    class Analyzer:
        calls = 0
        def compute_attention_from_qk(self, _):
            self.calls += 1
            return self.calls
        def attn2score(self, weights, ranges, method):
            assert method == "sum_normalize"
            return [weights + ranges[0][0]]
    analyzer = Analyzer()
    first = module.attention_range_scores(analyzer, (1, 3), (4, 6), (-20, -1))
    second = module.attention_range_scores(analyzer, (1, 3), (4, 6), (-20, -1))
    assert first == ({"score": [2]}, {"score": [5]})
    assert second == ({"score": [3]}, {"score": [6]})
    assert analyzer.calls == 2


def test_health_does_not_wait_for_model_lock():
    module = load_server()
    module._model_loaded = True
    module._mode = "attention"
    entered, release = threading.Event(), threading.Event()
    def blocked_probe(data):
        entered.set()
        assert release.wait(5)
        return {"attention_to_goal": 0.5}
    module.handle_attention = blocked_probe
    server = module.ThreadingHTTPServer(("127.0.0.1", 0), module.ProbeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % server.server_port
    outcomes = []
    def probe():
        with urllib.request.urlopen(url + "/probe", data=b'{"prompt":"test"}', timeout=8) as r:
            outcomes.append(json.load(r))
    worker = threading.Thread(target=probe)
    worker.start()
    try:
        assert entered.wait(3)
        with urllib.request.urlopen(url + "/health", timeout=1) as response:
            health = json.load(response)
        assert health["request_stats"]["active_requests"] == 1
    finally:
        release.set()
        worker.join(5)
        server.shutdown()
        server.server_close()
        thread.join(2)
    assert outcomes == [{"attention_to_goal": 0.5}]
    assert module._stats["completed_requests"] == 1
    assert module._stats["active_requests"] == 0


def test_exact_scores_with_real_qk_math(monkeypatch):
    torch = pytest.importorskip("torch")
    root = Path(__file__).parents[1]
    # Load the CPU analyzer without importing the GPU model-server package.
    package = root / "third_party/vLLM-Hook/vllm_hook_plugins/vllm_hook_plugins"
    spec = importlib.util.spec_from_file_location("vllm_hook_plugins.run_utils", package / "run_utils.py")
    utilities = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utilities)
    monkeypatch.setitem(sys.modules, "vllm_hook_plugins.run_utils", utilities)
    spec = importlib.util.spec_from_file_location("qk_math_under_test", package / "analyzers/attention_tracker_analyzer.py")
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    module = load_server()
    rng = torch.Generator().manual_seed(741)
    cache = {"config": {"num_attention_heads": 4, "num_key_value_heads": 2,
                        "head_dim": 8, "attention_multiplier": 8 ** -0.5},
             "qk_cache": {"layer.1": {"layer_num": 1,
                 "q": [torch.randn(32, generator=rng)],
                 "k_all": [torch.randn(48, 16, generator=rng)]}}}
    monkeypatch.setattr(impl, "latest_run_id", lambda _: "request-local-fixture")
    monkeypatch.setattr(impl, "load_and_merge_qk_cache", lambda *_: cache)
    analyzer = impl.AttntrackerAnalyzer("unused", {1: [0, 1, 2, 3]})
    goal, tool, context = (0, 5), (7, 21), (-20, -1)
    expected = tuple(analyzer.analyze({"input_range": (span, context),
                                      "attn_func": "sum_normalize"}) for span in (goal, tool))
    actual = module.attention_range_scores(analyzer, goal, tool, context)
    assert actual == expected
