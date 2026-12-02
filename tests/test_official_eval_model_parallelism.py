import contextlib
import importlib.util
import threading
from unittest import mock
import types
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "official_eval", Path(__file__).resolve().parents[1] / "scripts/run_yingboyun_comparison_official_eval.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ModelParallelismTest(unittest.TestCase):
    def test_both_methods_finish_before_shared_image_cleanup(self):
        evaluator = module.OfficialEvaluator.__new__(module.OfficialEvaluator)
        evaluator.args = types.SimpleNamespace(model_workers=2)
        evaluator.models = {name: {"case": {"model_patch": name}} for name in ("a", "b")}
        evaluator.summary_lock = threading.Lock()
        done = set()
        cleaned = []
        barrier = threading.Barrier(2, timeout=3)
        evaluator.read_status = lambda model, case: {"status": "unresolved"} if model in done else None
        evaluator.external_dind_lease = contextlib.nullcontext
        evaluator.ensure_image = lambda case: ("daemon", "remote", "local")

        def evaluate(model, case, prediction, daemon, image):
            self.assertEqual(prediction["model_patch"], model)
            barrier.wait()
            done.add(model)

        def cleanup(remote, local):
            self.assertEqual(done, {"a", "b"})
            cleaned.append((remote, local))

        evaluator.evaluate_model = evaluate
        evaluator.cleanup_image = cleanup
        evaluator.write_summary = lambda: None
        evaluator.intercase_yield_seconds = 0
        evaluator.process_case("case")
        self.assertEqual(cleaned, [("remote", "local")])

    def test_intercase_yield_happens_after_dind_lease_is_released(self):
        evaluator = module.OfficialEvaluator.__new__(module.OfficialEvaluator)
        evaluator.args = types.SimpleNamespace(model_workers=1)
        evaluator.models = {"a": {"case": {"model_patch": "patch"}}}
        evaluator.summary_lock = threading.Lock()
        evaluator.intercase_yield_seconds = 90
        events = []

        @contextlib.contextmanager
        def lease():
            events.append("lease-enter")
            yield
            events.append("lease-exit")

        evaluator.read_status = lambda model, case: (
            {"status": "unresolved"} if "evaluated" in events else None
        )
        evaluator.external_dind_lease = lease
        evaluator.ensure_image = lambda case: ("daemon", "remote", "local")
        evaluator.evaluate_model = lambda *args: events.append("evaluated")
        evaluator.cleanup_image = lambda *args: events.append("cleanup")
        evaluator.write_summary = lambda: events.append("summary")
        with mock.patch.object(module.time, "sleep", lambda seconds: events.append(("yield", seconds))):
            evaluator.process_case("case")

        self.assertLess(events.index("lease-exit"), events.index(("yield", 90)))


if __name__ == "__main__":
    unittest.main()
