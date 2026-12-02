import importlib.util
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


paths = load("workspace_paths", "mica/act_agent/workspace_paths.py")
logs = load("official_log_encoding", "scripts/official_log_encoding.py")
tools = load("tool_name_compat", "mica/act_agent/tool_name_compat.py")


class TransportRepairsTest(unittest.TestCase):
    def test_tool_suffix_repair_preserves_raw_and_arguments(self):
        call = SimpleNamespace(name="terminal<|channel|>commentary", arguments='{"command":"pwd"}')
        raw = {"tool_name": call.name}
        response = SimpleNamespace(message=SimpleNamespace(tool_calls=[call]), raw_response=raw)
        result = tools.repair_response(response, [SimpleNamespace(name="terminal")])
        self.assertEqual(result.message.tool_calls[0].name, "terminal")
        self.assertEqual(result.message.tool_calls[0].arguments, call.arguments)
        self.assertEqual(response.message.tool_calls[0].name, "terminal<|channel|>commentary")
        self.assertIs(result.raw_response, raw)
        self.assertEqual(tools.normalize_tool_name("unknown<|channel|>commentary", {"terminal"}),
                         "unknown<|channel|>commentary")
        self.assertEqual(tools.normalize_tool_name("terminal_suffix", {"terminal"}), "terminal_suffix")

    def test_same_case_oci_root_only_and_file_suffix(self):
        old = "/root/.cache/mica/swebench_repos/image_oci_django__django-12113_L2-AgentTracer_abc_123"
        new = "/root/.cache/mica/swebench_repos/image_oci_django__django-12113_rewind_r1_def_456"
        other = "/root/.cache/mica/swebench_repos/image_oci_django__django-999_L2-AgentTracer_abc"
        original = f"cd {old}; view {old}/django/db/models.py; other {other}"
        result = paths.rewrite_workspace_references(original, new, "django__django-12113")
        self.assertEqual(result, f"cd {new}; view {new}/django/db/models.py; other {other}")
        self.assertIn(old, original)
        self.assertEqual(paths.rewrite_workspace_references(result, new, "django__django-12113"), result)
        legacy = old.replace("image_oci_", "image_")
        self.assertEqual(paths.rewrite_workspace_references(legacy + "/manage.py", new,
                                                          "django__django-12113"), new + "/manage.py")

    def test_invalid_bytes_preserve_original_and_test_markers(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test_output.txt"
            raw = b"test_a PASSED\nnoise \xac\xff\nFAILED test_b\n"
            p.write_bytes(raw)
            rendered = logs.readable_test_log(p)
            self.assertEqual(p.read_bytes(), raw)
            self.assertEqual(rendered.read_text(), "test_a PASSED\nnoise \\xac\\xff\nFAILED test_b\n")
            self.assertTrue(rendered.with_suffix(".txt.encoding.json").is_file())

    def test_utf8_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test_output.txt"
            p.write_text("test_ok PASSED\n")
            self.assertEqual(logs.readable_test_log(p), p)


if __name__ == "__main__":
    unittest.main()
