import json
from types import SimpleNamespace

import pytest

from mica.evaluation.localized_redo import (
    FrozenLocalizationResult,
    RedoEvidence,
    SkillMatch,
    assert_reused_pure_localization,
    assert_rollback_matches_locator,
    compose_redo_feedback,
    compose_redo_feedback_v4,
    compose_redo_feedback_v5,
    freeze_localization,
    persist_frozen_localization,
    load_frozen_localization,
    load_frozen_mi_calibration,
    validate_locator_payload,
)


def localization(**overrides):
    values = dict(
        locator_backend="agenttracer", error_step=7, error_step_id="s7",
        error_type="goal_drift", error_reason="ignored failing observation",
        locator_feedback="return to the failed edit", locator_raw_output="raw",
        confidence=0.8, trajectory_digest="digest",
    )
    values.update(overrides)
    return FrozenLocalizationResult(**values)


def evidence(**overrides):
    values = dict(
        mi_probe_ran=True, mi_doc_ids=("MI-1",),
        mi_raw_values={"entropy": {"value": 0.91, "_source": "real"}},
        mi_interpretation="the tool observation was under-used",
        skill_retrieval_ran=True,
        skills=(SkillMatch("skill-1", 0.71, "file/API entities match", "run target test"),),
        skill_query="task repo.py API step action observation signature reason",
    )
    values.update(overrides)
    return RedoEvidence(**values)


def test_locator_payload_cannot_contain_mi_or_skills():
    validate_locator_payload({"task": "x", "window": [{"action": "edit"}]})
    with pytest.raises(AssertionError, match="forbidden locator input"):
        validate_locator_payload({"task": "x", "mi_doc_ids": ["MI-1"]})
    with pytest.raises(AssertionError, match="forbidden locator input"):
        validate_locator_payload({"task": "x", "window": [{"skill_similarity": 0.8}]})


def test_localization_is_frozen_and_rollback_must_match():
    loc = localization()
    loc.assert_same_location(error_step=7, error_step_id="s7")
    with pytest.raises(AssertionError, match="attempted to modify"):
        loc.assert_same_location(error_step=6, error_step_id="s6")
    assert_rollback_matches_locator(loc, 7)
    with pytest.raises(AssertionError, match="rollback_step"):
        assert_rollback_matches_locator(loc, 6)


def test_abstention_cannot_rollback():
    loc = localization(error_step=None, error_step_id="", abstained=True)
    assert_rollback_matches_locator(loc, None)
    with pytest.raises(AssertionError, match="abstained"):
        assert_rollback_matches_locator(loc, 7)


def test_incomplete_mi_fails_closed():
    assert not evidence(mi_doc_ids=()).automatic_redo_ready
    with pytest.raises(RuntimeError, match="fail closed"):
        compose_redo_feedback(localization(), evidence(mi_doc_ids=()), next_actions="redo")


def test_mock_or_approximate_mi_fails_closed():
    assert not evidence(
        mi_raw_values={"entropy": {"value": 0.91, "_mock": True}}
    ).automatic_redo_ready
    assert not evidence(
        mi_raw_values={"entropy": {"value": 0.91, "_approx": True}}
    ).automatic_redo_ready


def test_no_skill_match_is_explicit_and_still_auditable():
    row = evidence(skills=(), no_skill_match=True)
    assert row.automatic_redo_ready
    feedback = compose_redo_feedback(localization(), row, next_actions="edit and test")
    assert "no_skill_match" in feedback
    assert "1. Frozen locator diagnosis" in feedback
    assert "2. Calibrated MI summary" in feedback
    assert "3. Frozen train skills" in feedback
    assert "4. Redo and verification [PRESERVE]" in feedback


def test_v4_preserves_locator_and_adds_no_conflicting_code_proposal():
    loc = localization(locator_feedback=(
        "Implement __radd__ as return other + self._wrapped."
    ))
    feedback = compose_redo_feedback_v4(
        loc, evidence(skills=(), no_skill_match=True)
    )
    assert feedback.startswith(loc.locator_feedback)
    assert "no_skill_match" in feedback
    assert "return self.__add__(other)" not in feedback
    assert feedback.endswith("A test script or feedback message alone is not a repair.")


def test_v5_retry_is_grounded_in_validator_without_changing_locator():
    loc = localization(locator_feedback="Pure locator: inspect schema.py at step 7.")
    row = evidence(skills=(), no_skill_match=True)
    first = compose_redo_feedback_v5(loc, row)
    retry = compose_redo_feedback_v5(
        loc, row,
        previous_validation_output=(
            "Traceback\nValueError: Found wrong number (0) of constraints\n"
        ),
        previous_patch_nonempty=True,
    )
    assert first.startswith(loc.locator_feedback)
    assert retry.startswith(loc.locator_feedback)
    assert "[MICA addendum" in retry
    assert "ValueError: Found wrong number (0) of constraints" in retry
    assert "Prior patch did not pass validation" in retry
    assert "error step: 7" in retry
    assert "return self.__add__(other)" not in retry


def test_act_feedback_is_bounded_and_full_evidence_is_audit_only():
    calibration = {
        "frozen": True,
        "calibration_split": "train_dev",
        "heldout_test_observation_count": 0,
        "phase_thresholds": {
            "edit": {
                "entropy_threshold": 0.90,
                "top1_probability_threshold": 0.18,
                "top1_top2_margin_threshold": 0.03,
                "goal_alignment_threshold": 0.40,
            }
        },
    }
    secret_audit_detail = "FULL_AUDIT_ONLY_" + "x" * 1000
    row = evidence(
        mi_raw_values={
            "get_logits_entropy": {
                "entropy_norm": 0.95, "top1_prob": 0.12,
                "top1_top2_margin": 0.01, "_source": "real",
            },
            "get_hidden_state_norm": {"layer_norms": {"24": 25882.9}},
        },
        mi_interpretation=secret_audit_detail,
        execution_phase="edit",
        mi_calibration=calibration,
        skill_query=(
            "Task description: repair the concrete repository API contract\n"
            "Repository/file/API entities: django/utils/decorators.py method_decorator\n"
            "Error signature: assertion failed in decorators.tests"
        ),
        skills=(SkillMatch(
            "skill-1", 0.71, "file/API entities match",
            "Inspect the target decorator implementation, preserve the API contract, "
            "then execute the focused regression test before broader validation. " * 4,
        ),),
    )
    feedback = compose_redo_feedback(
        localization(), row,
        next_actions=(
            "Re-open the exact target file and compare the locator-selected action "
            "with the failing observation. Make the smallest relevant correction, "
            "run decorators.tests, inspect the diff, and only then run broader tests. " * 5
        ),
    )
    assert len(feedback) <= 6000
    assert feedback.startswith(localization().locator_feedback)
    assert len(feedback) - len(localization().locator_feedback) <= 1900
    assert "frozen calibration=train_dev" in feedback
    assert "FULL_AUDIT_ONLY" not in feedback
    assert "25882.9" not in feedback
    assert "[summary truncated]" not in feedback
    assert "Re-open the exact target file" in feedback.split(
        "4. Redo and verification [PRESERVE]", 1
    )[1]
    audit = row.to_audit_dict()
    assert secret_audit_detail in audit["mi_interpretation"]
    assert audit["mi_raw_values"]["get_hidden_state_norm"]["layer_norms"]["24"] == 25882.9
    assert audit["skill_guidance"]


def test_long_mi_and_skills_never_truncate_concrete_redo_tail():
    action = (
        "Re-open the locator-selected target, inspect the failing observation, "
        "make the smallest repository change, run the focused regression test, "
        "inspect the real target diff, and then run the broader relevant suite. "
        "REDO_SENTINEL"
    )
    row = evidence(
        mi_doc_ids=("MI-VERY-LONG-1", "MI-VERY-LONG-2"),
        mi_interpretation="mechanism evidence " * 200,
        skill_query=(
            "Task description: " + "task " * 100 + "\n"
            "Repository/file/API entities: sphinx/writers/latex.py LaTeXTranslator\n"
            "Error signature: whitespace regression in inline literal rendering"
        ),
        skills=tuple(
            SkillMatch(
                f"skill-{index}", 0.75 - index / 100,
                "entity-compatible",
                "detailed but supporting skill guidance " * 100,
            )
            for index in range(3)
        ),
    )
    pure_locator_feedback = "original pure locator feedback " * 100
    feedback = compose_redo_feedback(
        localization(
            error_reason="locator reason " * 100,
            locator_feedback=pure_locator_feedback,
        ),
        row,
        next_actions=action,
    )
    assert len(feedback) <= 6000
    assert feedback.startswith(pure_locator_feedback)
    assert len(feedback) - len(pure_locator_feedback) <= 1900
    assert "[summary truncated]" not in feedback
    assert "4. Redo and verification [PRESERVE]" in feedback
    assert feedback.endswith(action)
    assert "REDO_SENTINEL" in feedback


def test_frozen_mi_calibration_rejects_test_tuning(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "frozen": True, "calibration_split": "train_dev",
        "heldout_test_observation_count": 1,
        "phase_thresholds": {"explore": {"entropy_threshold": 0.9}},
    }))
    with pytest.raises(ValueError, match="held-out"):
        load_frozen_mi_calibration(path)


def test_immutable_localization_store_never_overwrites(tmp_path):
    path = tmp_path / "case.json"
    persist_frozen_localization(path, localization())
    persist_frozen_localization(path, localization())
    assert json.loads(path.read_text())["error_step"] == 7
    with pytest.raises(RuntimeError, match="changed on resume"):
        persist_frozen_localization(path, localization(error_step=8, error_step_id="s8"))


def test_immutable_localization_resume_reuses_exact_artifact(tmp_path):
    path = tmp_path / "case.json"
    payload = [{"step_id": "s7", "step_index": 7}]
    frozen = freeze_localization(
        locator_backend="agenttracer",
        attribution=SimpleNamespace(
            error_step_index=7,
            error_step_id="s7",
            reason="ignored failing observation",
            error_type="goal_drift",
            raw_output="raw",
            confidence=0.8,
            abstained=False,
        ),
        trajectory_payload=payload,
    )
    persist_frozen_localization(path, frozen)
    loaded = load_frozen_localization(
        path,
        locator_backend="agenttracer",
        trajectory_payload=payload,
    )
    assert loaded == frozen
    assert loaded.immutable_digest == frozen.immutable_digest
    with pytest.raises(RuntimeError, match="trajectory changed"):
        load_frozen_localization(
            path,
            locator_backend="agenttracer",
            trajectory_payload=[{"step_id": "different", "step_index": 7}],
        )


def test_new_l1_reuses_pure_first_round_without_reason_or_step_drift():
    pure = {
        "feedback_method": "agenttracer_v2",
        "error_step_index": 7,
        "error_step_id": "later-pure-step",
        "locate_reason": "ignored failing observation",
        "rounds": [{
            "error_step_id": "s7",
            "ca_feedback": "pure locator's original feedback",
        }],
    }
    loc = localization(locator_feedback="pure locator's original feedback")
    assert_reused_pure_localization(loc, pure)
    with pytest.raises(RuntimeError, match="differs from the reused pure-method"):
        assert_reused_pure_localization(
            localization(error_step=8, error_step_id="s8"), pure
        )
    with pytest.raises(RuntimeError, match="differs from the reused pure-method"):
        assert_reused_pure_localization(
            localization(error_reason="L1-selected alternative reason"), pure
        )
