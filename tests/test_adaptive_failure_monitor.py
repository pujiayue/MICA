from __future__ import annotations

import json

import pytest

from mirca.evaluation.adaptive_failure_monitor import (
    AdaptiveFailureRuntimeMonitor,
    AdaptiveFailureTaxonomy,
    canonical_id_sha256,
)


def _taxonomy_file(tmp_path, *, status="frozen"):
    path = tmp_path / "taxonomy.json"
    path.write_text(json.dumps({
        "method": "adamast_inspired_simplified_monitor",
        "status": status,
        "model": "openai/Qwen3.6-35B-A3B",
        "source_task_ids": ["train__1"],
        "forbidden_test_ids_sha256": canonical_id_sha256(["test__1"]),
        "codes": [{
            "code": "C.1",
            "name": "VALIDATION_WITHOUT_REPRODUCTION",
            "axis": "C",
            "definition": "The agent edits before reproducing the reported behavior.",
            "evidence": ["No failing command appears before an edit."],
            "mitigation": "Reproduce the failure and make the smallest supported edit.",
        }],
        "iaa_gate": {"passed": False, "annotators": 0},
    }))
    return path


def test_taxonomy_load_and_hash_are_stable(tmp_path):
    taxonomy = AdaptiveFailureTaxonomy.load(_taxonomy_file(tmp_path))
    assert taxonomy.codes[0].code == "C.1"
    assert taxonomy.full_adamast_protocol is False
    assert taxonomy.sha256 == taxonomy.sha256


def test_runtime_monitor_fires_three_checkpoints_without_judge_calls(tmp_path):
    monitor = AdaptiveFailureRuntimeMonitor(
        AdaptiveFailureTaxonomy.load(_taxonomy_file(tmp_path)),
        exploration_actions=2,
        fallback_post_edit_actions=2,
    )
    assert "C.1" in monitor.system_prompt()
    assert monitor.note_for_action(
        action_type="terminal", action_content="ls", step_index=1
    ) is None
    assert monitor.note_for_action(
        action_type="terminal", action_content="rg broken", step_index=2
    )[0] == "post_exploration"
    assert monitor.note_for_action(
        action_type="file_editor",
        action_content='file_editor: {"command": "str_replace"}',
        step_index=3,
    )[0] == "post_first_edit"
    assert monitor.note_for_action(
        action_type="terminal", action_content="python -m pytest -q", step_index=4
    )[0] == "pre_submission"
    report = monitor.report()
    assert report["all_required_fired"] is True
    assert report["runtime_extra_llm_calls"] == 0


def test_file_view_is_not_misclassified_as_edit(tmp_path):
    monitor = AdaptiveFailureRuntimeMonitor(
        AdaptiveFailureTaxonomy.load(_taxonomy_file(tmp_path)),
        exploration_actions=3,
    )
    assert monitor.note_for_action(
        action_type="file_editor",
        action_content='file_editor: {"command": "view", "path": "x.py"}',
        step_index=1,
    ) is None
    assert monitor.note_for_action(
        action_type="terminal", action_content="rg symbol", step_index=3
    )[0] == "post_exploration"
    assert monitor.note_for_action(
        action_type="file_editor",
        action_content='file_editor: {"command": "str_replace", "path": "x.py"}',
        step_index=4,
    )[0] == "post_first_edit"


def test_invalid_axis_is_rejected(tmp_path):
    path = _taxonomy_file(tmp_path)
    value = json.loads(path.read_text())
    value["codes"][0]["axis"] = "D"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="invalid axis"):
        AdaptiveFailureTaxonomy.load(path)


def test_canonical_id_hash_is_order_independent():
    assert canonical_id_sha256(["b", "a"]) == canonical_id_sha256(["a", "b"])
