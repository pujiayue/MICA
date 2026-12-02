import json
import hashlib
import math

import pytest

from mica.evaluation.three_layer_scheduler import (
    CAMonitorResult, CAVerdict, L2RuntimeScheduler, L2TriggerConfig,
    CorrectedExecutionResult, GateAction, L3ExperienceInjector,
    MultiSignalGateConfig, SequentialMultiMIGate, StepRuntimeSignal,
    TransactionalL2Scheduler, validate_new_l1_knowledge_manifest,
    prepend_l3_instructions,
)
from mica.evaluation.localized_redo import (
    FrozenLocalizationResult, RedoEvidence, SkillMatch,
)
from mica.evaluation.dual_agent_runner import DualAgentConfig, DualAgentRunner


def test_l2_normalized_entropy_triggers_ca_and_rewind():
    scheduler = L2RuntimeScheduler(L2TriggerConfig(entropy_norm_threshold=0.8))
    signal = StepRuntimeSignal(
        "s7", 7, "terminal", "pytest tests/test_x.py",
        logits_entropy=0.85 * math.log(20), entropy_k=20, top1_prob=0.30,
    )
    calls = []
    record = scheduler.process_step(
        signal,
        lambda *_: CAMonitorResult(CAVerdict.STEP_ERROR, "Run the targeted test."),
        lambda step, feedback: calls.append((step, feedback)) or True,
    )
    assert record.trigger_reasons == ("entropy",)
    assert record.ca_verdict == "step_error"
    assert record.rollback_step == 7
    assert record.rerun_success is True
    assert calls == [(7, "Run the targeted test.")]


def test_formal_l2_requires_train_calibrated_entropy_threshold(tmp_path):
    with pytest.raises(ValueError, match="calibrated"):
        L2TriggerConfig().formal_ready()
    manifest = tmp_path / "entropy.json"
    manifest.write_text(json.dumps({
        "frozen": True,
        "split_role": "train",
        "metric": "topk_normalized_entropy",
        "threshold": 0.73,
        "test_observation_count": 0,
    }))
    config = L2TriggerConfig.from_frozen_manifest(manifest)
    config.formal_ready()
    assert config.entropy_norm_threshold == 0.73


def test_formal_l2_runner_requires_scheduler_and_live_entropy_probe():
    base = dict(act_config={}, critical_config={}, dry_run=True, formal_l2=True)
    with pytest.raises(ValueError, match="runtime scheduler"):
        DualAgentRunner(DualAgentConfig(**base))

    scheduler = L2RuntimeScheduler(L2TriggerConfig(entropy_norm_threshold=0.5))
    with pytest.raises(ValueError, match="entropy probe"):
        DualAgentRunner(DualAgentConfig(
            **base,
            l2_runtime_scheduler=scheduler,
            l2_ca_monitor=lambda *_: None,
        ))


def test_formal_l2_rejects_threshold_using_test_observations(tmp_path):
    manifest = tmp_path / "bad_entropy.json"
    manifest.write_text(json.dumps({
        "frozen": True,
        "split_role": "train",
        "metric": "topk_normalized_entropy",
        "threshold": 0.5,
        "test_observation_count": 1,
    }))
    with pytest.raises(ValueError, match="test observations"):
        L2TriggerConfig.from_frozen_manifest(manifest)


def test_l2_real_error_text_triggers_when_pipeline_masks_exit_code():
    signal = StepRuntimeSignal(
        "real-step-13", 13, "terminal",
        "python django/test/runtests.py auth_tests.test_tokens | head -50",
        "python: can't open file 'django/test/runtests.py': "
        "[Errno 2] No such file or directory\n[exit_code=0]", 0,
    )
    decision = L2RuntimeScheduler().evaluate(signal)
    assert decision.triggered
    assert "env_error" in decision.trigger_reasons


def test_l2_infra_error_is_separated_from_model_failure():
    signal = StepRuntimeSignal(
        "infra", 1, "terminal", "docker run ...",
        "Cannot connect to the Docker daemon socket: permission denied", 1,
    )
    decision = L2RuntimeScheduler().evaluate(signal)
    assert decision.infra_error
    assert not decision.triggered


def _write_library(path, source_task="train__case-1"):
    path.write_text(json.dumps({
        "skills": [{
            "name": "goal_anchor",
            "content": "## When to apply\nWhen stuck.\n## Steps\n1. Re-read the goal.\n"
                       "## MI signal indicators\nprivate\n## MI insight\nprivate",
            "metadata": {
                "source_tasks": [source_task],
                "source_benchmark": "swebench_lite",
            },
        }]
    }), encoding="utf-8")


def test_l3_is_frozen_pre_case_only_and_strips_developer_sections(tmp_path):
    library = tmp_path / "library.json"
    _write_library(library)
    bundle = L3ExperienceInjector(library, max_chars=1000).build_for_case(
        "test__case-2"
    )
    full = prepend_l3_instructions("BASE INSTRUCTIONS", bundle)
    assert full.startswith("## MICA L3")
    assert full.endswith("BASE INSTRUCTIONS")
    assert "MI insight" not in full
    assert bundle.experience_names == ("goal_anchor",)


def test_l3_rejects_source_target_overlap(tmp_path):
    library = tmp_path / "library.json"
    _write_library(library)
    with pytest.raises(ValueError, match="leakage guard"):
        L3ExperienceInjector(library).build_for_case("train__case-1")


def test_formal_l3_requires_frozen_successful_l1_manifest(tmp_path):
    library = tmp_path / "library.json"
    _write_library(library)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "source_method": "formal_l1",
        "frozen": True,
        "official_resolved_source_count": 1,
        "test_trajectory_count": 0,
        "experience_count": 1,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }))
    injector = L3ExperienceInjector(
        library,
        manifest_path=manifest,
        require_formal_manifest=True,
    )
    assert injector.build_for_case(
        "heldout__case-2", "The agent is stuck and should re-read the goal."
    ).experience_names == ("goal_anchor",)


def test_formal_l3_requires_context_and_selects_only_applicable_experience(tmp_path):
    library = tmp_path / "library.json"
    library.write_text(json.dumps({"skills": [
        {
            "name": "goal_anchor",
            "document": "Use when the task goal is being ignored.",
            "content": "## Steps\nRe-read the original goal and constraints.",
            "metadata": {"source_tasks": ["django__train-1"],
                         "source_benchmark": "swebench_verified",
                         "error_type_origin": "goal_drift"},
        },
        {
            "name": "tool_contract",
            "document": "Use when a shell tool argument contract is uncertain.",
            "content": "## Steps\nInspect tool syntax before execution.",
            "metadata": {"source_tasks": ["sympy__train-2"],
                         "source_benchmark": "swebench_verified",
                         "error_type_origin": "tool_planning_inconsistency"},
        },
    ]}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "source_method": "formal_l1", "frozen": True,
        "official_resolved_source_count": 2, "test_trajectory_count": 0,
        "experience_count": 2,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }))
    injector = L3ExperienceInjector(
        library, manifest_path=manifest, require_formal_manifest=True,
        max_experiences=1,
    )
    with pytest.raises(ValueError, match="requires case context"):
        injector.build_for_case("heldout__case-3")
    bundle = injector.build_for_case(
        "heldout__case-3", "The shell tool syntax and argument contract are uncertain."
    )
    assert bundle.experience_names == ("tool_contract",)


def _new_config(**overrides):
    values = dict(
        model="gptoss-20b", dataset="swe_lite", execution_phase="edit",
        entropy_threshold=0.8, entropy_delta_threshold=0.15,
        top1_probability_threshold=0.2, top1_top2_margin_threshold=0.08,
        goal_alignment_threshold=0.4, goal_alignment_delta_threshold=-0.2,
        tool_observation_consistency_threshold=0.4,
        sequence_window=3, sequence_required=2,
        independent_signal_required=2, cooldown_steps=4,
        max_strong_interventions=2, locator_window_steps=8,
    )
    values.update(overrides)
    return MultiSignalGateConfig(**values)


def _signal(index, **overrides):
    values = dict(
        step_id=f"s{index}", step_index=index, action_type="terminal",
        action_content="inspect", observation="ok", logits_entropy=0.2,
        entropy_k=20, top1_prob=0.8, top1_top2_margin=0.5,
        goal_alignment=0.9, goal_alignment_delta=0.0,
        tool_observation_consistency=0.9, execution_phase="edit",
    )
    values.update(overrides)
    return StepRuntimeSignal(**values)


def test_new_gate_first_weak_anomaly_warns_and_two_of_three_inspects():
    gate = SequentialMultiMIGate(_new_config())
    first = gate.evaluate(_signal(1, top1_prob=0.1))
    second = gate.evaluate(_signal(2, top1_prob=0.1))
    assert first.action is GateAction.WARN
    assert second.action is GateAction.INSPECT
    assert "low_top1_probability" in second.signal_names
    assert "rollback_step" not in second.__dict__


def test_new_gate_two_independent_signals_inspect_immediately():
    gate = SequentialMultiMIGate(_new_config())
    decision = gate.evaluate(_signal(
        1, top1_prob=0.1, tool_observation_consistency=0.1,
    ))
    assert decision.action is GateAction.INSPECT
    assert decision.risk_branch == "confident_error"


def test_new_gate_rejects_cross_phase_calibration():
    gate = SequentialMultiMIGate(_new_config(execution_phase="edit"))
    with pytest.raises(ValueError, match="frozen calibration"):
        gate.evaluate(_signal(1, execution_phase="test"))


def test_new_gate_uses_frozen_phase_specific_thresholds(tmp_path):
    names = {
        "entropy_threshold": 0.8,
        "entropy_delta_threshold": 0.15,
        "top1_probability_threshold": 0.2,
        "top1_top2_margin_threshold": 0.08,
        "goal_alignment_threshold": 0.4,
        "goal_alignment_delta_threshold": -0.2,
        "tool_observation_consistency_threshold": 0.4,
    }
    manifest = tmp_path / "phase_gate.json"
    manifest.write_text(json.dumps({
        "calibration_key": {
            "model": "gptoss-20b", "dataset": "swe_lite",
            "execution_phase": "phase_aware",
        },
        "phase_thresholds": {
            "explore": {**names, "top1_probability_threshold": 0.05},
            "edit": names,
            "test": {**names, "top1_probability_threshold": 0.7},
        },
        "frozen": True, "calibration_split": "train_dev",
        "heldout_test_observation_count": 0,
    }))
    config = MultiSignalGateConfig.from_frozen_manifest(
        manifest, model="gptoss-20b", dataset="swe_lite",
        execution_phase="phase_aware",
    )
    gate = SequentialMultiMIGate(config)
    assert gate.evaluate(_signal(
        1, execution_phase="explore", top1_prob=0.1,
    )).action is GateAction.CONTINUE
    assert gate.evaluate(_signal(
        2, execution_phase="test", top1_prob=0.1,
    )).action is GateAction.WARN


def test_new_gate_hard_trigger_and_cooldown_and_intervention_cap():
    gate = SequentialMultiMIGate(_new_config(cooldown_steps=2, max_strong_interventions=1))
    assert gate.evaluate(_signal(1, test_failure=True)).action is GateAction.INSPECT
    gate.record_strong_intervention()
    assert gate.evaluate(_signal(2, test_failure=True)).action is GateAction.WARN
    assert gate.evaluate(_signal(3, test_failure=True)).action is GateAction.WARN
    assert gate.evaluate(_signal(4, test_failure=True)).action is GateAction.WARN
    assert gate.strong_interventions == 1


class _Checkpoint:
    def __init__(self, step, complete=True):
        self.error_step = step
        self.complete = complete
        self.calls = 0

    def restore(self):
        self.calls += 1
        return {
            name: self.complete
            for name in (
                "workspace", "conversation", "action_observation",
                "tool_state", "cursor", "budget",
            )
        }


def _frozen(step=1, abstained=False):
    return FrozenLocalizationResult(
        locator_backend="agenttracer",
        error_step=None if abstained else step,
        error_step_id="" if abstained else f"s{step}",
        error_type="goal_drift", error_reason="reason",
        locator_feedback="feedback", locator_raw_output="raw",
        confidence=0.8, abstained=abstained,
    )


def _evidence(**overrides):
    values = dict(
        mi_probe_ran=True, mi_doc_ids=("MI-1",),
        mi_raw_values={"entropy": {"value": 0.9}},
        mi_interpretation="ignored observation", skill_retrieval_ran=True,
        skills=(SkillMatch("skill-1", 0.7, "entity match", "rerun test"),),
    )
    values.update(overrides)
    return RedoEvidence(**values)


def test_new_l2_locator_step_is_the_only_rollback_step_and_metrics_are_split():
    request_payloads = []
    checkpoint = _Checkpoint(1)
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda request: request_payloads.append(request.to_locator_payload()) or _frozen(1),
        evidence_provider=lambda *_: _evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(
            correction_dispatch_success=True, corrected_action_generated=True,
            corrected_action_executed=True, target_path_changed=True,
            patch_nonempty=True, targeted_test_success=True,
            post_intervention_validation_success=True,
        ),
        localization_recorder=lambda _: None,
    )
    record = scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, test_failure=True), checkpoint=checkpoint,
    )
    assert record.trigger_step == 1
    assert record.locator_step == 1
    assert record.rollback_step == 1
    assert record.checkpoint_restore_success
    assert record.correction_dispatch_success
    assert record.corrected_action_executed
    assert record.post_intervention_validation_success
    assert checkpoint.calls == 1
    assert request_payloads and "mi_doc_ids" not in str(request_payloads[0])


def test_new_l2_abstention_warns_and_never_restores():
    checkpoint = _Checkpoint(1)
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda _: _frozen(abstained=True),
        evidence_provider=lambda *_: pytest.fail("MI must not run after abstention"),
        redo_executor=lambda *_: pytest.fail("redo must not run after abstention"),
        localization_recorder=lambda _: None,
    )
    record = scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, environment_error=True), checkpoint=checkpoint,
    )
    assert record.gate_action == "warn"
    assert record.locator_abstained
    assert record.rollback_step is None
    assert checkpoint.calls == 0


def test_new_l2_missing_mi_audit_fails_closed_without_restore():
    checkpoint = _Checkpoint(1)
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda _: _frozen(),
        evidence_provider=lambda *_: _evidence(mi_doc_ids=()),
        redo_executor=lambda *_: pytest.fail("redo must not run"),
        localization_recorder=lambda _: None,
    )
    record = scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, test_failure=True), checkpoint=checkpoint,
    )
    assert record.fail_closed_reason == "incomplete_mi_or_skill_audit"
    assert record.rollback_step is None
    assert checkpoint.calls == 0


def test_new_l2_incomplete_transaction_aborts_case():
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda _: _frozen(), evidence_provider=lambda *_: _evidence(),
        redo_executor=lambda *_: pytest.fail("redo must not run"),
        localization_recorder=lambda _: None,
    )
    record = scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, test_failure=True), checkpoint=_Checkpoint(1, complete=False),
    )
    assert record.abort_case
    assert record.fail_closed_reason == "transaction_restore_incomplete"
    assert not record.correction_dispatch_success


def test_new_l2_dispatch_alone_is_not_intervention_success():
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda _: _frozen(), evidence_provider=lambda *_: _evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(
            correction_dispatch_success=True,
        ),
        localization_recorder=lambda _: None,
    )
    record = scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, test_failure=True), checkpoint=_Checkpoint(1),
    )
    assert record.correction_dispatch_success
    assert not record.post_intervention_validation_success


def test_new_l2_corrected_step_replaces_failed_window_suffix():
    locations = []
    scheduler = TransactionalL2Scheduler(
        _new_config(), locator_backend="agenttracer",
        locator=lambda request: locations.append(request.window) or _frozen(1),
        evidence_provider=lambda *_: _evidence(),
        redo_executor=lambda *_: CorrectedExecutionResult(
            correction_dispatch_success=True,
            corrected_action_generated=True,
            corrected_action_executed=True,
        ),
        localization_recorder=lambda _: None,
    )
    scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(1, test_failure=True), checkpoint=_Checkpoint(1),
    )
    corrected = _signal(1, action_content="corrected action")
    scheduler.commit_corrected_step(rollback_step=1, corrected_signal=corrected)
    scheduler.process_step(
        task_id="case", task_description="task",
        signal=_signal(2), checkpoint=_Checkpoint(2),
    )
    assert scheduler._history[0].action_content == "corrected action"
    assert [row.step_index for row in scheduler._history] == [1, 2]


def test_new_l2_requires_k_l1_new_not_old_library(tmp_path):
    library = tmp_path / "library.json"
    library.write_text('{"skills": []}')
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    base = {
        "knowledge_id": "K_L1_new", "source_method": "L1-AgentTracer",
        "frozen": True, "split_role": "train", "test_trajectory_count": 0,
        "official_resolved_source_count": 1, "experience_count": 1,
        "library_sha256": digest,
    }
    manifest.write_text(json.dumps(base))
    assert validate_new_l1_knowledge_manifest(library, manifest)["knowledge_id"] == "K_L1_new"
    base["source_method"] = "old_L1"
    manifest.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="new L1"):
        validate_new_l1_knowledge_manifest(library, manifest)


def test_new_l2_allows_only_explicit_user_authorized_train_reuse(tmp_path):
    library = tmp_path / "inventory.json"
    library.write_text('{"skills": [{"name": "frozen"}]}')
    manifest = tmp_path / "reuse.json"
    payload = {
        "knowledge_id": "K_train_reused_user_authorized",
        "source_method": "formal_skills_training", "reuse_authorized": True,
        "reuse_reason": "User requested reuse of the original MI and skills.",
        "frozen": True, "split_role": "train",
        "official_resolved_source_count": 10, "experience_count": 1,
        "test_trajectory_count": 0,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }
    manifest.write_text(json.dumps(payload))
    assert validate_new_l1_knowledge_manifest(library, manifest)[
        "knowledge_id"
    ] == "K_train_reused_user_authorized"
    payload["reuse_authorized"] = False
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="reuse_authorized"):
        validate_new_l1_knowledge_manifest(library, manifest)
