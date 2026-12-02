"""Scheduling must never change L3 membership or frozen trajectory evidence."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "prepare_l3", Path(__file__).resolve().parents[1] / "scripts/prepare_new_l3_fallback.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class StreamingInputsTest(unittest.TestCase):
    def test_pending_and_eval_errors_are_not_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, status in (("a", "unresolved"), ("b", "resolved"), ("c", "eval_error")):
                (root / f"{name}.json").write_text(json.dumps({"status": status}))
            self.assertEqual(module.official_statuses(list("abcd"), root, True),
                             {"a": "unresolved", "b": "resolved"})
            with self.assertRaises(RuntimeError):
                module.official_statuses(list("abcd"), root, False)

    def test_incremental_freeze_and_terminal_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "status"
            status.mkdir()
            (root / "ids.json").write_text('["a", "b"]')
            trajectory = root / "a.jsonl"
            trajectory.write_text('{"record_type":"finish","success":true,"final_patch":""}\n')
            rows = [{"task_id": "a", "generation_complete": True,
                     "terminal_unresolved": True, "final_patch": "",
                     "trajectory_path": str(trajectory)}, {"task_id": "b"}]
            (root / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (status / "a.json").write_text('{"status":"unresolved"}')
            fake = types.ModuleType("mica.evaluation.new_method_entry")
            fake.NewOnlineExperimentEntry = lambda **kwargs: types.SimpleNamespace(validate=lambda: {})
            argv = ["prepare", "--method", "L3-AgentTracer", "--model-id", "test",
                    "--all-test", str(root / "ids.json"), "--l2-results", str(root / "results.jsonl"),
                    "--l2-status-dir", str(status), "--calibration", str(root / "calibration"),
                    "--knowledge-library", str(root / "library"), "--knowledge-manifest", str(root / "manifest"),
                    "--output-dir", str(root / "output"), "--allow-partial"]
            with patch.dict(sys.modules, {"mica.evaluation.new_method_entry": fake}), patch.object(sys, "argv", argv):
                self.assertEqual(module.main(), 0)
                identity = root / "output/METHOD_IDENTITY.json"
                self.assertFalse(json.loads(identity.read_text())["input_selection_complete"])
                derived = root / "output/input_trajectories/a.jsonl"
                digest = module.sha(derived)
                (status / "b.json").write_text('{"status":"resolved"}')
                self.assertEqual(module.main(), 0)
                self.assertTrue(json.loads(identity.read_text())["input_selection_complete"])
                self.assertEqual(module.sha(derived), digest)
                trajectory.write_text(trajectory.read_text() + '{}\n')
                with self.assertRaisesRegex(RuntimeError, "trajectory changed"):
                    module.main()


if __name__ == "__main__":
    unittest.main()
