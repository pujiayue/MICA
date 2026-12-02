from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class ReleaseGuardTests(unittest.TestCase):
    def test_protocol_forbids_swe_gym(self) -> None:
        protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
        self.assertIn("SWE-Gym/SWE-Gym", protocol["forbidden_sources"])
        self.assertFalse(protocol["datasets"]["hybridgym_issue_localization"]["enabled"])

    def test_lite_protocol_is_frozen_train150_test150(self) -> None:
        protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
        dataset = protocol["datasets"]["swe_lite"]
        self.assertEqual(dataset["paper_train_count"], 150)
        self.assertEqual(dataset["paper_test_count"], 150)
        train = ROOT / dataset["paper_train_ids"]
        test = ROOT / dataset["paper_test_ids"]
        train_ids = {row for row in train.read_text().splitlines() if row}
        test_ids = {row for row in test.read_text().splitlines() if row}
        self.assertEqual(len(train_ids), 150)
        self.assertEqual(len(test_ids), 150)
        self.assertFalse(train_ids & test_ids)
        manifest = json.loads(
            (
                ROOT
                / "data/splits/skills_train_mini50_protocol_20260824/manifest.json"
            ).read_text()
        )["datasets"]["swe_lite"]
        for role, path in (("train", train), ("test", test)):
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                manifest[role]["sha256"],
            )

    def test_verified_protocol_is_frozen_train350_mini50(self) -> None:
        protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
        dataset = protocol["datasets"]["swe_verified"]
        self.assertEqual(dataset["paper_train_count"], 350)
        self.assertEqual(dataset["paper_test_count"], 50)
        train = ROOT / dataset["paper_train_ids"]
        test = ROOT / dataset["paper_test_ids"]
        train_ids = {row for row in train.read_text().splitlines() if row}
        test_ids = {row for row in test.read_text().splitlines() if row}
        self.assertEqual(len(train_ids), 350)
        self.assertEqual(len(test_ids), 50)
        self.assertFalse(train_ids & test_ids)

    def test_gaia_protocol_is_isolated_train110_dev20_test35(self) -> None:
        protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
        dataset = protocol["datasets"]["gaia"]
        expected = {"train": 110, "dev": 20, "test": 35}
        seen = {}
        manifest_path = ROOT / "data/splits/gaia_protocol_20260826/manifest.json"
        if not manifest_path.is_file():
            self.skipTest("GAIA split assets are not bundled with the public SWE-bench release")
        manifest = json.loads(manifest_path.read_text())
        for role, count in expected.items():
            path = ROOT / dataset[f"paper_{role}_ids"]
            ids = {row for row in path.read_text().splitlines() if row}
            self.assertEqual(len(ids), count)
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                manifest["splits"][role]["sha256"],
            )
            seen[role] = ids
        self.assertFalse(seen["train"] & seen["dev"])
        self.assertFalse(seen["train"] & seen["test"])
        self.assertFalse(seen["dev"] & seen["test"])

    def test_corrected_method_identities_are_disjoint(self) -> None:
        protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
        self.assertTrue(
            {"formal_l1", "formal_l2", "formal_l3"}.issubset(protocol["methods"])
        )
        self.assertNotIn("mica_l1", protocol["methods"])
        self.assertEqual(
            set(protocol["retained_analysis_methods"]),
            {
                "analysis_direct_feedback_rewind",
                "analysis_mi_feedback_rewind",
                "analysis_memory_feedback_rewind",
            },
        )

    def test_canonical_runtime_has_no_server_absolute_paths(self) -> None:
        files = [
            ROOT / "README.md",
            ROOT / ".env.example",
            ROOT / "scripts/run_ca_rewind_loop.py",
            *sorted((ROOT / "scripts/repro").glob("*")),
        ]
        for path in files:
            if not path.is_file():
                continue
            text = path.read_text(errors="replace")
            self.assertNotIn("/new_disk1/", text, path)
            self.assertNotIn("/new_disk4/", text, path)

    def test_recovery_runner_does_not_load_forbidden_training_metadata(self) -> None:
        source = (ROOT / "scripts/run_ca_rewind_loop.py").read_text()
        self.assertNotIn("SWEGYM_METADATA_PARQUET", source)
        self.assertIn("OFFLINE_ASSET_MISSING", source)
        self.assertIn("OFFLINE_COMMIT_MISSING", source)

    def test_comparison_baselines_cannot_enter_recovery(self) -> None:
        source = (ROOT / "scripts/repro/run_swe_recovery.sh").read_text()
        self.assertIn("no-feedback/no-rewind comparison", source)
        self.assertNotIn('flags+=(--feedback-baseline "$method")', source)

    def test_recovery_runner_enforces_corrected_method_contracts(self) -> None:
        source = (ROOT / "scripts/repro/run_swe_recovery.sh").read_text()
        self.assertIn("--method-contract formal_l1", source)
        self.assertIn("--locator multi_candidate_mi", source)
        self.assertIn("--skill-retrieval-top-k 3", source)
        self.assertIn("--require-faiss-skills", source)
        self.assertIn('--task-metadata "$task_metadata"', source)
        self.assertIn("analysis_memory_feedback_rewind", source)

    def test_all_swe_entrypoints_use_the_current_mini50_protocol(self) -> None:
        for relative in (
            "scripts/repro/bootstrap_online.sh",
            "scripts/repro/run_offline.sh",
            "scripts/repro/run_formal_online_swe.sh",
        ):
            source = (ROOT / relative).read_text()
            self.assertIn("skills_train_mini50_protocol_20260824", source)
            self.assertIn("swe_verified_test50.txt", source)
            self.assertNotIn("swe_verified_test150.txt", source)
        release_source = (ROOT / "scripts/repro/release_manifest.py").read_text()
        self.assertNotIn("frozen_four_dataset_protocol_20260816", release_source)
        self.assertIn("gaia_protocol_20260826", release_source)

    def test_dataset_bootstrap_emits_runner_metadata_json(self) -> None:
        source = (ROOT / "scripts/repro/download_datasets.py").read_text()
        self.assertIn('metadata_output = destination / "tasks.json"', source)
        self.assertIn("payloads = [output, metadata_output]", source)
        self.assertNotIn("mica_l1|mica_l2|mica_l3", source)

    def test_formal_l2_l3_have_a_separate_online_entrypoint(self) -> None:
        source = (ROOT / "scripts/repro/run_formal_online_swe.sh").read_text()
        self.assertIn("formal_l2|formal_l3", source)
        self.assertIn("run_formal_mica_online_swe_20260826.py", source)
        recovery = (ROOT / "scripts/repro/run_swe_recovery.sh").read_text()
        self.assertIn("is not a post-failure recovery method", recovery)

    def test_runbook_and_portable_guards_are_released(self) -> None:
        readme = (ROOT / "README.md").read_text()
        for command in (
            "scripts/repro/bootstrap_online.sh",
            "scripts/repro/run_offline.sh",
            "scripts/run_ca_rewind_loop.py",
            "scripts/run_new_l2_swe_lite.py",
            "scripts/run_formal_mica_online_swe_20260826.py",
            "swebench.harness.run_evaluation",
        ):
            self.assertIn(command, readme)
        self.assertTrue((ROOT / "docs/PAPER_CHAPTER_3_METHODS.md").is_file())
        self.assertTrue((ROOT / "scripts/repro/experiment_preflight.py").is_file())
        self.assertTrue((ROOT / "scripts/repro/gpu_idle_audit.py").is_file())

    def test_generation_gate_keeps_empty_patch_and_retries_infra(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            (temp / "select.txt").write_text("a\nb\n")
            (temp / "output.jsonl").write_text(
                json.dumps({"instance_id": "a", "model_patch": ""}) + "\n"
                + json.dumps({"instance_id": "b", "error": "Docker timeout"}) + "\n"
            )
            run = subprocess.run(
                [sys.executable, str(ROOT / "scripts/repro/generation_gate.py"),
                 "--select", str(temp / "select.txt"), "--input-glob", str(temp / "output.jsonl"),
                 "--ready", str(temp / "ready.jsonl"), "--retry", str(temp / "retry.jsonl"),
                 "--quarantine", str(temp / "quarantine.jsonl"), "--summary", str(temp / "summary.json")],
                check=False,
            )
            self.assertEqual(run.returncode, 3)
            self.assertEqual(json.loads((temp / "ready.jsonl").read_text())["instance_id"], "a")
            self.assertEqual(json.loads((temp / "retry.jsonl").read_text())["instance_id"], "b")

    def test_evaluation_gate_requires_binary_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            (temp / "select.txt").write_text("a\nb\n")
            (temp / "status.jsonl").write_text(
                json.dumps({"instance_id": "a", "status": "resolved"}) + "\n"
                + json.dumps({"instance_id": "b", "status": "eval_error"}) + "\n"
            )
            run = subprocess.run(
                [sys.executable, str(ROOT / "scripts/repro/evaluation_gate.py"),
                 "--select", str(temp / "select.txt"), "--status", str(temp / "status.jsonl"),
                 "--manifest", str(temp / "manifest.json")], check=False
            )
            self.assertEqual(run.returncode, 4)
            self.assertFalse(json.loads((temp / "manifest.json").read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
