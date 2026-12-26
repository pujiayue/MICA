"""Live, fail-closed bindings for the 2026-09-17 transactional SWE L2.

This module binds the transport-neutral scheduler to real probes, the two
allowed independent locators, and the frozen diagnostic-skill retriever.  It
does not own workspace/conversation restoration; that is deliberately supplied
by the benchmark transport as the redo executor.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from mirca.act_agent.trajectory_recorder import (
    TrajectoryMeta,
    TrajectoryRecorder,
    TrajectoryStep,
)
from mirca.evaluation.feedback_baselines import (
    HistoricalDirectProvider,
    LLMJudgeFeedbackProvider,
)
from mirca.evaluation.localized_redo import (
    FrozenLocalizationResult,
    RedoEvidence,
    SkillMatch,
    freeze_localization,
)
from mirca.evaluation.new_method_entry import NewOnlineExperimentEntry
from mirca.evaluation.three_layer_scheduler import (
    StepRuntimeSignal,
    WindowLocalizationRequest,
)


_TEST_RE = re.compile(r"(?:pytest|tox|unittest|test(?:s|ing)?\b|check\b|verify)", re.I)
_EDIT_RE = re.compile(
    r"(?:apply_patch|str_replace|create_file|write_file|sed\s+-i|cat\s*>|"
    r"file_editor|patch\b)", re.I,
)
_ERROR_RE = re.compile(
    r"(?:\bFAILED\b|AssertionError|Traceback \(most recent call last\)|"
    r"\b[A-Za-z]+Error:|\b[A-Za-z]+Exception:|command not found|"
    r"no such file or directory|patch does not apply)", re.I,
)


def execution_phase(step: TrajectoryStep) -> str:
    payload = (step.metadata or {}).get("action_payload", {})
    if step.action_type == "file_editor":
        return "explore" if payload.get("command") == "view" else "edit"
    # Classify the executed tool/action, not the model's narrative about future tests.
    text = str(payload.get("command") or step.action_content)
    if _TEST_RE.search(text):
        return "test"
    if _EDIT_RE.search(text) or "edit" in (step.action_type or "").lower():
        return "edit"
    return "explore"


def observation_exit_code(text: str) -> int | None:
    match = re.search(r"(?:\[exit_code=|command completed with exit code )(-?\d+)", text or "")
    return int(match.group(1)) if match else None


def environment_error(text: str, code: int | None) -> bool:
    # Printed source containing 'Error'/'FAILED' is not an executed tool failure.
    return code is not None and code != 0


def step_environment_error(step: TrajectoryStep) -> bool:
    """Use real tool status only; quoted source text is not a hard error."""
    metadata = step.metadata or {}
    if metadata.get("tool_error") is True:
        return True
    code = observation_exit_code(step.observation)
    return code is not None and code != 0


def observation_consistency(step: TrajectoryStep) -> float:
    code = observation_exit_code(step.observation)
    if code == 0:
        return 1.0
    if step_environment_error(step):
        return 0.5 if execution_phase(step) == "test" else 0.0
    return 0.75 if (step.observation or "").strip() else 0.25


def _real_probe_metrics(result: Any, required: Sequence[str]) -> dict[str, Any]:
    if not getattr(result, "success", False):
        raise RuntimeError(getattr(result, "error", "MI probe failed"))
    metrics = dict(result.metrics)
    if metrics.get("_mock") or metrics.get("_approx"):
        raise RuntimeError(f"new L2 rejects non-real probe source {metrics.get('_source')}")
    missing = [name for name in required if metrics.get(name) is None]
    if missing:
        raise RuntimeError(f"new L2 probe omitted required metrics: {missing}")
    return metrics


def _infer_error_type(reason: str) -> str:
    lowered = reason.lower()
    patterns = (
        ("tool_planning_inconsistency", r"tool|command|shell|argument"),
        ("goal_drift", r"goal|requirement|scope|off.track"),
        ("context_ignorance", r"observation|ignored|context|evidence"),
        ("early_commitment", r"premature|too early|before (?:checking|testing)"),
        ("overconfident_hallucination", r"hallucin|assum|without evidence"),
        ("knowledge_boundary_exceeded", r"dependency|environment|version|api"),
    )
    return next((name for name, pattern in patterns if re.search(pattern, lowered)), "other")


class NewL2LiveRuntime:
    """Real probes; current L2 uses only the monitored action for MI/skills."""

    def __init__(
        self,
        *,
        entry: NewOnlineExperimentEntry,
        config: Mapping[str, Any],
        skills_dir: str | Path,
        memory_dir: str | Path,
    ) -> None:
        from run_ca_rewind_loop import build_critical_agent

        self.entry = entry
        self.protocol = entry.validate()
        self.act_config = dict(config["llm"]["act_agent"])
        self.current_step_l2 = self.protocol["method"]["method_id"] == "L2"
        backend = self.protocol["method"]["locator_backend"]
        self.locator_backend = str(backend)
        self.locator_provider = None if self.current_step_l2 else (
            HistoricalDirectProvider(self.act_config)
            if backend == "agenttracer"
            else LLMJudgeFeedbackProvider.from_act_config(self.act_config)
        )
        self.online_locator = None
        if self.protocol["gate"].get("repair_revision") == "v2" and not self.current_step_l2:
            from mirca.evaluation.online_locator import OnlineWindowLocator
            self.online_locator = OnlineWindowLocator(self.act_config, self.locator_backend)
        self.critical_agent = build_critical_agent(
            dict(config),
            skills_dir=str(skills_dir),
            library_path=None,
            memory_dir=str(memory_dir),
            use_contrastive_memory=False,
            require_real_mi_hooks=True,
            skill_retrieval_top_k=3,
            require_faiss_skills=True,
        )
        # Manifest validation proves immutability, but the current-step method
        # must also consume the frozen new-L1 knowledge.  Index it alongside
        # the dataset-specific diagnostic skills without mutating either
        # source artifact.
        from mirca.critical_agent.skill_manager import Skill
        from mirca.critical_agent.frozen_skill_retriever import (
            FrozenDiagnosticSkillRetriever,
        )
        from mirca.skills.embedding_service import make_embedding_service

        payload_bytes = Path(entry.knowledge_library_path).read_bytes()
        self.knowledge_sha256 = hashlib.sha256(payload_bytes).hexdigest()
        payload = json.loads(payload_bytes)
        retriever = self.critical_agent._frozen_skill_retriever
        combined = list(retriever._skills)
        for row in payload["skills"]:
            metadata = row.get("metadata") or {}
            content = row.get("document") or row.get("content") or ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            combined.append(
                Skill(
                    skill_id="K_L1_new::" + row["name"],
                    name=row["name"],
                    version=self.knowledge_sha256[:16],
                    applicable_error_types=[
                        metadata.get("error_type_origin", "other")
                    ],
                    analysis_procedure=content,
                    tool_calls=[],
                    success_criteria=(
                        "Issue-specific official external validation must pass."
                    ),
                    description=content,
                    provenance_status="frozen_train_new_L1",
                )
            )
        self.critical_agent._frozen_skill_retriever = (
            FrozenDiagnosticSkillRetriever(
                combined, make_embedding_service(mock=False)
            )
        )
        self.logits_probe = self.critical_agent.probes.get("get_logits_entropy")
        self.attention_probe = self.critical_agent.probes.get("get_attention_to_goal")
        if self.logits_probe is None or self.attention_probe is None:
            raise RuntimeError("new L2 requires live logits and direct-attention probes")
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="new-l2-mi")
        self.reset_for_case()

    def reset_for_case(self) -> None:
        self._previous_by_phase: dict[str, dict[str, Any]] = {}

    def restore_probe_state(self, value: Mapping[str, Any]) -> None:
        self._previous_by_phase = {
            str(key): dict(metrics)
            for key, metrics in value.items()
            if isinstance(metrics, Mapping)
        }

    def probe_state(self) -> dict[str, dict[str, Any]]:
        return {
            phase: dict(metrics)
            for phase, metrics in self._previous_by_phase.items()
        }

    def measure_step(
        self,
        *,
        step: TrajectoryStep,
        trajectory_path: str | Path,
        accepted_steps: Sequence[TrajectoryStep],
    ) -> StepRuntimeSignal:
        logits_future = self._pool.submit(
            self.logits_probe.analyze, step.step_id, str(trajectory_path)
        )
        attention_future = self._pool.submit(
            self.attention_probe.analyze, step.step_id, str(trajectory_path)
        )
        logits = _real_probe_metrics(
            logits_future.result(),
            ("logits_entropy", "entropy_k", "top1_prob", "top1_top2_margin"),
        )
        attention = _real_probe_metrics(
            attention_future.result(),
            ("attention_to_goal", "attention_to_last_tool"),
        )
        phase = execution_phase(step)
        key = "previous_action" if self.online_locator is not None else phase
        previous = self._previous_by_phase.get(key, {})
        current = {**logits, **attention}
        self._previous_by_phase[key] = current
        code = observation_exit_code(step.observation)
        is_env_error = step_environment_error(step)
        previous_action = accepted_steps[-2].action_content if len(accepted_steps) > 1 else ""
        repeated = bool(
            previous_action.strip()
            and re.sub(r"\s+", " ", previous_action).strip().lower()
            == re.sub(r"\s+", " ", step.action_content).strip().lower()
        )
        return StepRuntimeSignal(
            step_id=step.step_id,
            step_index=step.step_index,
            action_type=step.action_type,
            action_content=step.action_content,
            observation=step.observation,
            exit_code=code,
            logits_entropy=float(logits["logits_entropy"]),
            entropy_k=int(logits["entropy_k"]),
            top1_prob=float(logits["top1_prob"]),
            probe_is_mock=False,
            entropy_delta=(
                float(logits["entropy_norm"] - previous["entropy_norm"])
                if previous.get("entropy_norm") is not None else 0.0
            ),
            top1_top2_margin=float(logits["top1_top2_margin"]),
            goal_alignment=float(attention["attention_to_goal"]),
            goal_alignment_delta=(
                float(attention["attention_to_goal"] - previous["attention_to_goal"])
                if previous.get("attention_to_goal") is not None else 0.0
            ),
            tool_observation_consistency=observation_consistency(step),
            environment_error=is_env_error,
            repeated_action=repeated,
            test_failure=phase == "test" and is_env_error,
            execution_phase=phase,
        )

    def _locate(self, request: WindowLocalizationRequest) -> FrozenLocalizationResult:
        if self.online_locator is not None:
            return self.online_locator.locate(request)
        payload = request.to_locator_payload()
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        prefix_path = self.entry.localization_artifact_root / (
            "prefix-" + hashlib.sha256(encoded).hexdigest() + ".json"
        )
        if not prefix_path.exists():
            with prefix_path.open("xb") as stream:
                stream.write(encoded)
        steps = [
            TrajectoryStep(
                step_id=row.step_id,
                step_index=row.step_index,
                timestamp="",
                action_type=row.action_type,
                action_content=row.action_content,
                observation=row.observation,
            )
            for row in request.window
        ]
        meta = TrajectoryMeta(
            trajectory_id=f"online-{request.task_id}-{request.trigger_step}",
            task_id=request.task_id,
            task_description=request.task_description,
            benchmark="swebench_lite",
            started_at="",
        )
        try:
            attribution = self.locator_provider.analyze(
                meta,
                steps,
                test_failure_output=steps[-1].observation if steps else "",
            )
            normalized = SimpleNamespace(
                error_step_index=attribution.error_step_index,
                error_step_id=attribution.error_step_id,
                reason=attribution.reason,
                error_type=_infer_error_type(attribution.reason),
                raw_output=attribution.raw_output,
                confidence=attribution.confidence,
                abstained=False,
            )
            feedback = attribution.feedback
        except Exception as exc:
            normalized = SimpleNamespace(
                error_step_index=None,
                error_step_id="",
                reason=f"locator infrastructure/parse failure: {exc}",
                error_type="other",
                raw_output=str(exc),
                confidence=None,
                abstained=True,
            )
            feedback = normalized.reason
        return freeze_localization(
            locator_backend=self.locator_backend,
            attribution=normalized,
            trajectory_payload=payload,
            locator_feedback=feedback,
            window_start_step=steps[0].step_index if steps else None,
            window_end_step=steps[-1].step_index if steps else None,
        )

    def _evidence(
        self,
        localization: FrozenLocalizationResult,
        request: WindowLocalizationRequest,
        trajectory_path: str | Path,
    ) -> RedoEvidence:
        # The online window is frozen before the persisted trajectory is read.
        # A transactional rewind can make that snapshot's step unavailable in
        # the current clean log.  Never choose a replacement step, and never
        # abort the entire Act run for missing MI evidence: the scheduler's
        # fail-closed path records a warning and skips this intervention.
        _, persisted_steps = TrajectoryRecorder.load(trajectory_path)
        if not any(
            step.step_id == localization.error_step_id
            and int(step.step_index) == int(localization.error_step)
            for step in persisted_steps
        ):
            return RedoEvidence(
                mi_probe_ran=False,
                mi_doc_ids=(),
                mi_raw_values={},
                mi_interpretation=(
                    "Frozen locator step absent from persisted clean trajectory; "
                    f"step={localization.error_step}, id={localization.error_step_id}. "
                    "No automatic rollback or MI/skills guidance was applied."
                ),
                skill_retrieval_ran=False,
                entity_type_check_passed=False,
                mi_calibration={"skip_reason": "frozen_step_not_persisted"},
            )
        # Locator error types are intentionally open vocabulary. Translate ONLY
        # the MI lookup key; never modify the frozen diagnosis or error step.
        mi_library = self.critical_agent._mi_lib
        supported = {t for card in mi_library._cards for t in card.all_error_types}
        analysis_error_type = mi_library._canonicalize(localization.error_type)
        if analysis_error_type not in supported:
            inferred = _infer_error_type(localization.error_reason)
            analysis_error_type = inferred if inferred in supported else "other"
        calibration = {**dict(self.protocol["gate"]),
                       "locator_error_type_original": localization.error_type,
                       "mi_lookup_error_type": analysis_error_type}
        result = self.critical_agent.analyze_frozen_location(
            str(trajectory_path),
            error_step_id=localization.error_step_id,
            error_step_index=int(localization.error_step),
            locator_reason=localization.error_reason,
            error_type=analysis_error_type,
            mi_calibration=calibration,
        )
        localization.assert_same_location(
            error_step=result.error_step_id and localization.error_step,
            error_step_id=result.error_step_id,
        )
        skills = tuple(
            SkillMatch(
                skill_id=str(skill_id),
                similarity=float(result.retrieved_skill_scores[index]),
                applicability="entity-typed frozen train skill match",
                guidance=(
                    str(result.retrieved_skill_guidance[index])
                    if index < len(result.retrieved_skill_guidance) else ""
                ),
                entity_types=tuple(
                    result.retrieved_skill_entity_types[index]
                    if index < len(result.retrieved_skill_entity_types) else ()
                ),
            )
            for index, skill_id in enumerate(result.retrieved_skill_ids)
        )
        return RedoEvidence(
            mi_probe_ran=bool(result.probe_results),
            mi_doc_ids=tuple(result.mi_doc_ids),
            mi_raw_values=dict(result.probe_results),
            mi_interpretation=result.mechanism_explanation,
            skill_retrieval_ran=bool(result.skill_retrieval_ran),
            skills=skills,
            no_skill_match=bool(result.skill_retrieval_ran and not skills),
            entity_type_check_passed=bool(result.entity_type_check_passed),
            skill_query=result.skill_query,
            execution_phase=result.execution_phase,
            mi_calibration=result.mi_calibration,
            skill_min_similarity=result.skill_min_similarity,
        )

    def _current_step_evidence(
        self, signal: StepRuntimeSignal, trajectory_path: str | Path,
    ) -> RedoEvidence:
        """Analyze the sampled action itself; never generate/select a location."""
        _, persisted_steps = TrajectoryRecorder.load(trajectory_path)
        if not any(step.step_id == signal.step_id and step.step_index == signal.step_index
                   for step in persisted_steps):
            raise RuntimeError("MI_INFRASTRUCTURE: current action is absent from trajectory")
        mi_library = self.critical_agent._mi_lib
        supported = {kind for card in mi_library._cards for kind in card.all_error_types}
        inferred = _infer_error_type(signal.observation)
        analysis_type = inferred if inferred in supported else "other"
        result = self.critical_agent.analyze_current_step(
            str(trajectory_path),
            step_id=signal.step_id,
            step_index=signal.step_index,
            trigger_reason=(
                "Frozen threshold2 exceeded at the CURRENT action only. "
                "Provide mechanism and redo guidance without selecting an error step. "
                f"Action: {signal.action_content[:500]}; observation: {signal.observation[:500]}"
            ),
            error_type=analysis_type,
            mi_calibration=dict(self.protocol["gate"]),
        )
        if result.error_step_id != signal.step_id:
            raise AssertionError("MI/skills tried to change the current action")
        skills = tuple(
            SkillMatch(
                skill_id=str(skill_id),
                similarity=float(result.retrieved_skill_scores[index]),
                applicability="entity-typed frozen train skill match",
                guidance=(str(result.retrieved_skill_guidance[index])
                          if index < len(result.retrieved_skill_guidance) else ""),
                entity_types=tuple(result.retrieved_skill_entity_types[index]
                                   if index < len(result.retrieved_skill_entity_types) else ()),
            )
            for index, skill_id in enumerate(result.retrieved_skill_ids)
        )
        return RedoEvidence(
            mi_probe_ran=bool(result.probe_results),
            mi_doc_ids=tuple(result.mi_doc_ids),
            mi_raw_values=dict(result.probe_results),
            mi_interpretation=result.mechanism_explanation,
            skill_retrieval_ran=bool(result.skill_retrieval_ran),
            skills=skills,
            no_skill_match=bool(result.skill_retrieval_ran and not skills),
            entity_type_check_passed=bool(result.entity_type_check_passed),
            skill_query=result.skill_query,
            execution_phase=result.execution_phase,
            mi_calibration=result.mi_calibration,
            skill_min_similarity=result.skill_min_similarity,
        )

    def build_scheduler(self, *, redo_executor: Any, trajectory_path: str | Path,
                        continuation_checkpoint_factory=None):
        if self.current_step_l2:
            from mirca.evaluation.adaptive_current_step_l2 import (
                AdaptiveCurrentStepConfig, CurrentStepL2Scheduler,
            )
            if continuation_checkpoint_factory is None:
                raise ValueError("current-step L2 needs a continuation checkpoint")
            return CurrentStepL2Scheduler(
                AdaptiveCurrentStepConfig(**self.protocol["gate"]),
                evidence_provider=lambda signal: self._current_step_evidence(
                    signal, trajectory_path),
                redo_executor=redo_executor,
                continuation_checkpoint_factory=continuation_checkpoint_factory,
            )
        return self.entry.build_scheduler(
            locator=self._locate,
            evidence_provider=lambda location, request: self._evidence(
                location, request, trajectory_path
            ),
            redo_executor=redo_executor,
            continuation_checkpoint_factory=continuation_checkpoint_factory,
        )
