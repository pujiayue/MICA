import hashlib
import json

import pytest

from mica.evaluation.new_method_entry import NewOnlineExperimentEntry


def _files(tmp_path, *, count=3, source="L1-new-combined"):
    select = tmp_path / "test.json"
    select.write_text(json.dumps([f"case-{index}" for index in range(count)]))
    library = tmp_path / "library.json"
    library.write_text('{"skills": [{"name": "x"}]}')
    knowledge = tmp_path / "knowledge.json"
    knowledge.write_text(json.dumps({
        "knowledge_id": "K_L1_new", "source_method": source,
        "frozen": True, "split_role": "train_dev",
        "official_resolved_source_count": 2, "experience_count": 1,
        "test_trajectory_count": 0,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }))
    calibration = tmp_path / "gate.json"
    calibration.write_text(json.dumps({
        "calibration_key": {
            "model": "gptoss-20b", "dataset": "swe_lite",
            "execution_phase": "edit",
        },
        "entropy_threshold": 0.8, "entropy_delta_threshold": 0.1,
        "top1_probability_threshold": 0.2,
        "top1_top2_margin_threshold": 0.08,
        "goal_alignment_threshold": 0.4,
        "goal_alignment_delta_threshold": -0.2,
        "tool_observation_consistency_threshold": 0.4,
        "frozen": True, "calibration_split": "train_dev",
        "heldout_test_observation_count": 0,
    }))
    return select, library, knowledge, calibration


def _entry(tmp_path, *, expected=3, method="L2-AgentTracer", source="L1-new-combined"):
    select, library, knowledge, calibration = _files(
        tmp_path, source=source
    )
    return NewOnlineExperimentEntry(
        method_id=method, model="gptoss-20b", dataset="swe_lite",
        execution_phase="edit", select_path=select,
        expected_all_test_count=expected, gate_calibration_path=calibration,
        knowledge_library_path=library, knowledge_manifest_path=knowledge,
        localization_artifact_root=tmp_path / "localizations",
    )


def test_new_online_entry_requires_prospective_all_test(tmp_path):
    with pytest.raises(ValueError, match="prospective all-test"):
        _entry(tmp_path, expected=4).validate()


def test_new_online_entry_accepts_only_new_l1_knowledge(tmp_path):
    with pytest.raises(ValueError, match="new L1"):
        _entry(tmp_path, source="old_L1").validate()


def test_new_online_entry_freezes_method_gate_and_knowledge(tmp_path):
    protocol = _entry(tmp_path).validate()
    assert protocol["method"]["method_id"] == "L2-AgentTracer"
    assert protocol["method"]["locator_backend"] == "agenttracer"
    assert protocol["prospective_all_test"]
    assert protocol["knowledge"]["knowledge_id"] == "K_L1_new"
