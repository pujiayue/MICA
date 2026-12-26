"""Critical Agent: mechanistic interpretability-based failure analysis."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from .skill_policy import MAIN_CUTOFF
from typing import Any, Optional


def _strip_thinking(raw: str) -> str:
    """Use the same final-answer extraction for paper IDs and JSON."""
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


def _extract_json(raw: str) -> dict:
    """Extract JSON from LLM response, handling think blocks and markdown code fences."""
    # Strip <think>...</think> blocks (Qwen3 style)
    raw = _strip_thinking(raw)
    # Strip markdown code fences
    raw = re.sub(r"```(?:json)?\s*([\s\S]*?)```", r"\1", raw).strip()
    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Find first {...} block
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {}


def _message_text(message: Any) -> str:
    """Read text from standard or reasoning-aware OpenAI responses.

    vLLM's GPT-OSS reasoning parser places otherwise valid free-text and JSON
    answers in ``reasoning_content`` while leaving ``content`` empty.  Keep
    the normal field first so non-reasoning models remain unchanged.
    """
    content = getattr(message, "content", None)
    if content:
        return str(content).strip()
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None)
        if value:
            return str(value).strip()
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for name in ("reasoning_content", "reasoning"):
            value = extra.get(name)
            if value:
                return str(value).strip()
    return ""


def _missing_qwen_final_content(model: str, message: Any) -> bool:
    """Return true when Qwen emitted reasoning but no final answer."""
    if "qwen" not in str(model).lower():
        return False
    content = getattr(message, "content", None)
    if content and str(content).strip():
        return False
    reasoning = getattr(message, "reasoning_content", None)
    if not reasoning:
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    return bool(reasoning and str(reasoning).strip())


_CANONICAL_ERROR_TYPES = {
    "shortcut_reasoning",
    "context_ignorance",
    "overconfident_hallucination",
    "goal_drift",
    "early_commitment",
    "representation_collapse",
    "cot_unfaithfulness",
    "attention_sink",
    "tool_planning_inconsistency",
    "knowledge_boundary_exceeded",
    "copy_suppression_failure",
    "other",
}


def _normalize_significance_payload(data: Any) -> dict[str, Any]:
    """Return the complete CA significance schema for imperfect LLM JSON.

    Qwen occasionally returns a useful diagnosis while omitting the literal
    ``is_significant`` key.  Callers previously indexed that key directly,
    turning one malformed response into a CA failure and, in the old L3
    supervisor, hundreds of retries of the same case.
    """
    payload = data if isinstance(data, dict) else {}
    identified = (
        payload.get("identified_step_id")
        or payload.get("error_step_id")
        or payload.get("step_id")
    )
    mechanism = str(
        payload.get("mechanism_explanation")
        or payload.get("mechanism")
        or payload.get("explanation")
        or ""
    ).strip()
    raw_significant = payload.get("is_significant", payload.get("significant"))
    if isinstance(raw_significant, str):
        is_significant = raw_significant.strip().lower() in {"true", "1", "yes"}
    elif raw_significant is None:
        # A concrete localized mechanism is itself sufficient evidence that the
        # model intended a significant finding, even if it omitted the flag.
        is_significant = bool(identified and mechanism)
    else:
        is_significant = bool(raw_significant)

    error_type = str(payload.get("error_type") or "other").strip().lower()
    if error_type not in _CANONICAL_ERROR_TYPES:
        error_type = "other"
    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence") or 0.0)))
    except (TypeError, ValueError):
        confidence = 0.0
    evidence = payload.get("quantitative_evidence") or []
    if isinstance(evidence, str):
        evidence = [evidence]
    elif not isinstance(evidence, list):
        evidence = []

    return {
        "is_significant": is_significant,
        "identified_step_id": str(identified) if identified is not None else None,
        "error_type": error_type,
        "mechanism_explanation": mechanism,
        "quantitative_evidence": [str(item) for item in evidence],
        "confidence": confidence,
        "why_not_significant": str(payload.get("why_not_significant") or ""),
    }


def _normalize_supervised_candidate_step_id(
    reported_step_id: Any,
    target_step_id: str,
    valid_step_ids: set[str],
) -> str:
    """Normalize formatting-only step references in supervised evolution.

    The CA analyzes exactly one locator-selected step whose UUID is included in
    its prompt and probe payload.  Some reasoning models still emit ``27``,
    ``Step 21``, ``ROOT_CAUSE_STEP``, or ``Step <uuid>`` in the JSON field.
    Preserve a different real UUID so JudgeLLM can reject a genuine location
    disagreement, but map formatting placeholders to the known candidate.
    """
    raw = str(reported_step_id or "").strip().strip("`\"'")
    if raw in valid_step_ids:
        return raw

    without_prefix = re.sub(
        r"(?i)^step(?:_id)?\s*[:#=-]?\s*", "", raw
    ).strip().strip("`\"'")
    if without_prefix in valid_step_ids:
        return without_prefix

    placeholder = without_prefix.upper().replace(" ", "_")
    if (
        not raw
        or re.fullmatch(r"\d+", without_prefix)
        or placeholder in {
            "ROOT_CAUSE_STEP",
            "TARGET_STEP",
            "TARGET_STEP_ID",
            "ERROR_STEP",
            "ERROR_STEP_ID",
            "CANDIDATE_STEP",
            "CANDIDATE_STEP_ID",
        }
    ):
        return target_step_id
    return raw

from openai import OpenAI

from mirca.probes.base_probe import ProbeToolRegistry
from mirca.critical_agent.skill_manager import SkillManager, SkillDecision
from mirca.critical_agent.knowledge_base import MIKnowledgeBase
from mirca.critical_agent.contrastive_memory import ContrastiveMemory
from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
from mirca.utils.logging import PhaseLogger, get_logger
from mirca.utils.prompt_loader import load_prompt
from mirca.skills.gep_bridge import GEPRuntime
from mirca.error_locator.tracerv2_locator import TracerV2Locator, TracerAttribution
from mirca.mi_doc_library import MIDocLibrary, MIDocCard

logger = get_logger("mirca.critical_agent")


@dataclass
class AnalysisResult:
    trajectory_id: str
    error_step_id: str
    predicted_step_id: str | None
    predicted_error_type: str | None
    mechanism_explanation: str
    quantitative_evidence: list[str]
    confidence: float
    skill_used: str | None
    skill_decision: str | None     # NOPE / UPDATE / ADD / FAILED
    skill_reasoning: str = ""
    judge_correct: bool | None = None
    judge_score: float | None = None
    judge_feedback: str | None = None
    tracer_mistake_reason: str | None = None  # tracerv2 direct attribution reason
    probe_results: dict | None = None         # raw MI probe metrics for MI doc feedback rendering
    no_error_detected: bool = False           # True → CA found no credible error, caller should skip rewind
    retrieved_skill_ids: list[str] = field(default_factory=list)
    retrieved_skill_scores: list[float] = field(default_factory=list)
    mi_doc_ids: list[str] = field(default_factory=list)
    candidate_analyses: list[dict[str, Any]] = field(default_factory=list)
    skill_retrieval_ran: bool = False
    skill_query: str = ""
    retrieved_skill_guidance: list[str] = field(default_factory=list)
    retrieved_skill_entity_types: list[list[str]] = field(default_factory=list)
    entity_type_check_passed: bool = True
    locator_step_frozen: bool = False
    execution_phase: str = "unknown"
    mi_calibration: dict[str, Any] = field(default_factory=dict)
    skill_min_similarity: float | None = None


@dataclass
class JudgeResult:
    correct: bool
    step_match: bool
    category_match: bool
    mechanism_quality: str
    score: float
    feedback: str


class JudgeLLM:
    """Independent judge that evaluates Critical Agent's analysis correctness."""

    def __init__(self, config: dict[str, Any]):
        self._client = OpenAI(
            api_key=config.get("api_key", "local-placeholder"),
            base_url=config.get("base_url"),
        )
        self.config = config

    def evaluate(
        self,
        predicted_step_id: str,
        predicted_error_type: str,
        mechanism_explanation: str,
        quantitative_evidence: list[str],
        ground_truth_step_id: str,
        ground_truth_error_type: str,
    ) -> JudgeResult:
        # Build user message with template variables
        full_prompt = load_prompt(
            "§JUDGE-01",
            ground_truth_step_id=ground_truth_step_id,
            ground_truth_error_type=ground_truth_error_type,
            predicted_step_id=predicted_step_id,
            predicted_error_type=predicted_error_type,
            mechanism_explanation=mechanism_explanation,
            quantitative_evidence="\n".join(quantitative_evidence),
        )
        # Split on either ASCII or Unicode colon after "**User Message**"
        for sep in ("**User Message**:", "**User Message**："):
            if sep in full_prompt:
                system_msg, user_text = full_prompt.split(sep, 1)
                break
        else:
            system_msg = "You are an independent evaluator."
            user_text = full_prompt

        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_msg.strip() or "You are an independent evaluator."},
                {"role": "user", "content": user_text.strip()},
            ],
            max_tokens=1024,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if _missing_qwen_final_content(
            self.config["model"], response.choices[0].message
        ):
            logger.warning(
                "judge response had reasoning but no final content; "
                "retrying once with Qwen thinking disabled"
            )
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[
                    {"role": "system", "content": system_msg.strip() or "You are an independent evaluator."},
                    {"role": "user", "content": user_text.strip()},
                ],
                max_tokens=1024,
                temperature=0.0,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        raw = _message_text(response.choices[0].message) or "{}"
        data = _extract_json(raw)

        return JudgeResult(
            correct=data.get("correct", False),
            step_match=data.get("step_match", False),
            category_match=data.get("category_match", False),
            mechanism_quality=data.get("mechanism_quality", "poor"),
            score=float(data.get("score", 0.0)),
            feedback=data.get("feedback", ""),
        )


class CriticalAgent:
    """
    Critical Agent: analyzes failed trajectories using MI tools and evolves skills.

    Training mode: receives ground truth error_step_id for judge verification.
    Testing mode: no ground truth; uses skills to locate error independently.
    """

    MAX_SKILL_ATTEMPTS = 5

    def __init__(
        self,
        config: dict[str, Any],
        probe_registry: ProbeToolRegistry,
        skill_manager: SkillManager,
        knowledge_base: MIKnowledgeBase,
        contrastive_memory: ContrastiveMemory | None,
        judge_config: dict[str, Any] | None = None,
        log_dir: str = "logs/phase3_skill_evolution",
        gep_runtime: Optional[GEPRuntime] = None,
        enable_thinking: bool = True,
        frozen_skill_retriever: Any = None,
        skill_retrieval_top_k: int = 0,
    ):
        self.config = config
        self.probes = probe_registry
        self.skills = skill_manager
        self.knowledge_base = knowledge_base
        self.memory = contrastive_memory
        self.judge = JudgeLLM(judge_config or config)
        self.log_dir = log_dir
        self.gep = gep_runtime  # optional; None = GEP disabled
        self.enable_thinking = enable_thinking
        self._frozen_skill_retriever = frozen_skill_retriever
        self._skill_retrieval_top_k = skill_retrieval_top_k
        self._client = OpenAI(
            api_key=config.get("api_key", "local-placeholder"),
            base_url=config.get("base_url"),
        )
        # extra_body passed to API calls that generate free-text (not JSON)
        self._thinking_extra = (
            {} if enable_thinking
            else {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        )
        # TracerV2 locator for direct attribution (AgentTracer-v2 protocol)
        # use_tracerv2=False → fallback to keyword heuristic (ablation mode)
        self._use_tracerv2: bool = bool(config.get("use_tracerv2", True))
        self._tracer = TracerV2Locator(config)
        # MI Doc Library: structured Skill Docs for error-type-driven method selection
        self._mi_lib = MIDocLibrary()

    def evolve(
        self,
        trajectory_path: str,
        error_step_id: str,
        ground_truth_error_type: str,
    ) -> AnalysisResult:
        """
        Training mode: propose a skill action using the ground-truth label.

        Note: error_step_id IS provided (from Location Loop ground truth),
        but error_type is NOT shown to the Critical Agent — only used for judge.
        This method is deliberately read-only: the caller must execute the Act
        recovery and call ``commit_training_outcome(..., recovered=True)``
        before NOPE/UPDATE/ADD may mutate the persistent library.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)

        # GEP: scan task context for signals before analysis
        gep_signals: list[str] = []
        gep_matches = []
        if self.gep is not None:
            gep_signals = self.gep.scan(
                task_description=meta.task_description,
                error_type=ground_truth_error_type,
            )
            gep_matches = self.gep.match(gep_signals)
            logger.debug("GEP scan: %d signals, %d gene matches", len(gep_signals), len(gep_matches))

        with PhaseLogger("skill_evolution", self.log_dir, meta.trajectory_id) as phase_log:
            phase_log.log("evolve_start", {
                "trajectory_id": meta.trajectory_id,
                "task_id": meta.task_id,
                "error_step_id": error_step_id,
                "gep_signals": gep_signals[:8],
                "gep_gene_matches": [m.name for m in gep_matches],
            })

            result = self._run_analysis_loop(
                trajectory_path, meta.trajectory_id, error_step_id,
                ground_truth_step_id=error_step_id,
                ground_truth_error_type=ground_truth_error_type,
                phase_log=phase_log,
                training_mode=True,
                research_mode=True,
            )

            # GEP: record event after analysis
            if self.gep is not None:
                outcome = "success" if result.judge_correct else "failed"
                score = result.judge_score or 0.0
                if gep_matches:
                    matched_gene = gep_matches[0].gene
                    self.gep.record(
                        gene_asset_id=matched_gene.asset_id,
                        signals_matched=gep_signals,
                        task_id=meta.task_id,
                        outcome_status=outcome,
                        outcome_score=score,
                        error_type=ground_truth_error_type,
                    )
                    self.gep.maybe_evolve(matched_gene)
                else:
                    self.gep.record_no_match(gep_signals, meta.task_id, outcome,
                                             error_type=ground_truth_error_type)

            phase_log.log("evolve_end", {
                "skill_decision": result.skill_decision,
                "judge_correct": result.judge_correct,
                "judge_score": result.judge_score,
            })
            return result

    def analyze_at_step(
        self,
        trajectory_path: str,
        error_step_id: str,
        locator_reason: str = "",
        error_type: str = "other",
        training_research: bool = False,
        external_knowledge: str = "",
    ) -> AnalysisResult:
        """Analyze an externally located step in read-only testing mode.

        ``evolve`` is a training API: it treats ``error_step_id`` as ground
        truth, invokes the judge, and may ADD/UPDATE skills. Formal recovery
        evaluation already has a predicted step from its locator, so using
        ``evolve`` there leaks test cases into the skill library and makes a
        zero-skill arm non-zero. This method preserves the external locator
        while running the same MI analysis loop with ``training_mode=False``.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        effective_error_type = error_type
        if not effective_error_type or effective_error_type == "other":
            source = locator_reason or self._get_step_context(steps, error_step_id)
            effective_error_type = self._infer_error_type_from_reason(source) or "other"

        with PhaseLogger("evaluation_at_step", self.log_dir, meta.trajectory_id) as phase_log:
            phase_log.log("external_attribution", {
                "error_step_id": error_step_id,
                "locator_reason": locator_reason,
                "inferred_error_type": effective_error_type,
            })
            result = self._run_analysis_loop(
                trajectory_path,
                meta.trajectory_id,
                error_step_id,
                ground_truth_step_id=None,
                ground_truth_error_type=effective_error_type,
                phase_log=phase_log,
                training_mode=False,
                research_mode=training_research,
                external_knowledge=external_knowledge,
            )
        result.tracer_mistake_reason = locator_reason
        return result

    def analyze_frozen_location(
        self,
        trajectory_path: str,
        *,
        error_step_id: str,
        error_step_index: int,
        locator_reason: str,
        error_type: str = "other",
        skill_min_similarity: float | None = MAIN_CUTOFF,
        mi_calibration: dict[str, Any] | None = None,
        analysis_source: str = "locator",
    ) -> AnalysisResult:
        """Enrich one fixed step without choosing another step.

        For L1 the fixed step comes from a locator. For current-step L2 it is
        the online-gate trigger step. Neither path may change that step.
        """
        if analysis_source not in {"locator", "online_gate"}:
            raise ValueError("invalid fixed-step analysis source")
        if self._frozen_skill_retriever is None or not self._skill_retrieval_top_k:
            raise RuntimeError("new MIRCA requires the frozen diagnostic-skill retriever")
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        target = next((step for step in steps if step.step_id == error_step_id), None)
        if target is None or int(target.step_index) != int(error_step_index):
            raise ValueError("frozen locator step is absent from the trajectory")

        phase_text = (
            f"{target.action_type}\n{target.action_content}\n"
            f"{getattr(target, 'raw_llm_output', '')}"
        )
        if re.search(r"(?:pytest|tox|unittest|test(?:s|ing)?\b|check\b|verify)", phase_text, re.I):
            execution_phase = "test"
        elif re.search(
            r"(?:apply_patch|str_replace|create_file|write_file|sed\s+-i|"
            r"file_editor|patch\b|\bedit\b)",
            phase_text,
            re.I,
        ):
            execution_phase = "edit"
        else:
            execution_phase = "explore"

        context = "\n".join(
            f"step={step.step_index} action={step.action_content[:500]} "
            f"observation={step.observation[:500]}"
            for step in steps
            if abs(int(step.step_index) - int(error_step_index)) <= 1
        )
        entity_text = " ".join(re.findall(
            r"(?:[A-Za-z_][\w-]*/)+[\w./-]+|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+",
            f"{meta.task_description}\n{target.action_content}\n{target.observation}",
        ))
        error_lines = [
            line.strip() for line in (target.observation or "").splitlines()
            if re.search(r"error|exception|failed|assert", line, re.I)
        ]
        error_signature = error_lines[-1][:500] if error_lines else ""
        skill_query = "\n".join((
            f"Task description: {meta.task_description}",
            f"Repository/file/API entities: {entity_text or '(none extracted)'}",
            f"{'Locator-selected' if analysis_source == 'locator' else 'Current monitored'} step: {error_step_index}",
            f"Action: {target.action_content}",
            f"Observation: {target.observation}",
            f"Error signature: {error_signature or '(none)'}",
            f"{'Locator' if analysis_source == 'locator' else 'Online trigger'} error type: {error_type}",
            f"{'Locator' if analysis_source == 'locator' else 'Online trigger'} reason: {locator_reason}",
        ))
        source_evidence = {}
        case_packet = getattr(self, "source_ablation", None)
        try:
            if case_packet:
                from .skill_policy import CASE_CUTOFF
                if skill_min_similarity != CASE_CUTOFF or analysis_source != "locator":
                    raise ValueError("wrong case-study retrieval protocol")
                ranked, scores = self._frozen_skill_retriever.retrieve_case(
                    skill_query, top_k=self._skill_retrieval_top_k, min_similarity=skill_min_similarity
                )
            else:
                retrieved = self._frozen_skill_retriever.retrieve(
                    skill_query,
                    top_k=self._skill_retrieval_top_k,
                    min_similarity=skill_min_similarity,
                    enforce_entity_types=True,
                )
        except Exception as exc:
            raise RuntimeError(f"SKILL_RETRIEVAL_INFRASTRUCTURE: {exc}") from exc
        if case_packet:
            from mirca.evaluation.source_ablation import eligible_skills, verify_packet
            source_evidence = verify_packet(case_packet, meta.task_id, trajectory_path,
                                            error_step_index, ranked, locator_reason)
            source_evidence["view_scores"] = scores
            retrieved = eligible_skills(ranked, source_evidence["applicable_skill_ids"])
        skill_context = self._frozen_skill_retriever.format_for_ca(retrieved)

        effective_type = error_type
        if not effective_type or effective_type == "other":
            effective_type = self._infer_error_type_from_reason(
                f"{locator_reason}\n{context}"
            ) or "other"
        mi_docs = self._mi_lib.select_for_context(
            effective_type,
            f"{skill_query}\n{context}",
            step_index=error_step_index,
            max_cost=2,
            max_results=2 if self.config.get("hybridgym_issue") else 1,
        )
        if not mi_docs:
            raise RuntimeError("MI_INFRASTRUCTURE: no MI method card matched frozen step")
        mi_doc_ids = [card.doc_id for card in mi_docs]

        registered = {
            definition["function"]["name"]
            for definition in self.probes.get_tool_definitions()
        }
        probe_names = list(dict.fromkeys(
            probe
            for card in mi_docs
            for probe in card.probes_required
            if probe in registered
        ))
        if not probe_names or set(probe_names)!={p for card in mi_docs for p in card.probes_required}:
            raise RuntimeError("MI_INFRASTRUCTURE: missing required probe")
        mode = getattr(self, "evidence_mode", "full")
        show_mi = mode in ("full","mi-only")
        show_skills = mode in ("full","skills-only")
        example = ""
        example_id = ""
        if self.memory is not None and analysis_source=="locator":
            hits = self.memory.retrieve_similar(meta.benchmark or "swebench_lite", trajectory_path, top_k=1)
            if hits:
                hit = hits[0]
                if not hit.success or hit.task_id==meta.task_id or hit.provenance.get("split_role")!="train":
                    raise ValueError("unverified training example")
                example_id = hit.task_id
                example = "\nOne successful training example (analogy only): "+json.dumps({
                    "task":hit.task_description[:400],
                    "actions":[str(x.get("action_content",""))[:160] for x in hit.key_steps[-4:]]},ensure_ascii=False)
        if source_evidence:
            mi_doc_ids = [source_evidence["card"]]

        with PhaseLogger(
            "frozen_location_evaluation", self.log_dir, meta.trajectory_id
        ) as phase_log:
            phase_log.log("immutable_external_attribution", {
                "error_step_id": error_step_id,
                "error_step_index": error_step_index,
                "locator_reason": locator_reason,
                "analysis_source": analysis_source,
                "error_type": effective_type,
                "skill_query": skill_query,
                "skill_ids": [row.skill.skill_id for row in retrieved],
                "skill_similarity": [row.cosine_similarity for row in retrieved],
                "mi_doc_ids": mi_doc_ids,
                "execution_phase": execution_phase,
                "skill_min_similarity": skill_min_similarity,
                "mi_calibration_source": (mi_calibration or {}).get("source_path", ""),
            })
            # This dedicated path deliberately does not call
            # _run_analysis_loop/_check_significance: both historical helpers ask
            # the Critical Agent to identify a step and therefore retain
            # re-localization semantics. Here the location is already immutable.
            probe_results = ({"sequence_source":source_evidence["readings"]} if source_evidence else
                self._execute_probes(trajectory_path, error_step_id, probe_names))
            phase_log.log("frozen_step_probes", {
                "probe_names": list(probe_results) if source_evidence else probe_names,
                "probe_results": probe_results,
            })
            analysis_report = ("Monitor feedback only" if mode=="monitor" else
                               source_evidence["diagnosis"] if source_evidence else self._run_analysis(
                meta,
                steps,
                error_step_id,
                probe_results if show_mi else {},
                contrastive_info=(
                    "The upstream locator result is immutable. Explain only how "
                    "to redo this selected step; do not identify or compare steps."
                    if analysis_source == "locator" else
                    "The online gate fixed the CURRENT action. Explain only how "
                    "to redo this action; do not locate, compare or rewind other steps."
                ) + "\nFrozen reason: " + locator_reason + example,
                mi_analysis_guide=self._mi_lib.get_analysis_guide(mi_docs[0].doc_id) if show_mi else "",
                paper_idea="",
                skill_context=skill_context if show_skills else "",
            ))
            phase_log.log("frozen_step_redo_analysis", {
                "analysis_report": analysis_report,
            })

        result = AnalysisResult(
            trajectory_id=meta.trajectory_id,
            error_step_id=error_step_id,
            predicted_step_id=error_step_id,
            predicted_error_type=effective_type,
            mechanism_explanation=analysis_report,
            quantitative_evidence=[],
            # No second-stage localization/significance judgment is performed;
            # do not manufacture a confidence score for this guidance-only pass.
            confidence=0.0,
            skill_used=None,
            skill_decision="FROZEN_REDO_GUIDANCE",
            tracer_mistake_reason=locator_reason,
            probe_results=probe_results,
        )
        result.retrieved_skill_ids = [row.skill.skill_id for row in retrieved]
        result.retrieved_skill_scores = [row.cosine_similarity for row in retrieved]
        result.retrieved_skill_guidance = [
            self._frozen_skill_retriever.format_for_ca([row]) for row in retrieved
        ]
        result.retrieved_skill_entity_types = [list(row.entity_types) for row in retrieved]
        result.skill_retrieval_ran = True
        result.training_example=example_id
        result.source_evidence=source_evidence
        result.skill_query = skill_query
        result.entity_type_check_passed = True
        result.mi_doc_ids = mi_doc_ids
        result.locator_step_frozen = analysis_source == "locator"
        result.execution_phase = execution_phase
        result.mi_calibration = json.loads(json.dumps(mi_calibration or {}, default=str))
        result.skill_min_similarity = skill_min_similarity
        if not result.probe_results:
            raise RuntimeError("MI_INFRASTRUCTURE: MI probes did not return raw values")
        return result

    def analyze_current_step(
        self,
        trajectory_path: str,
        *,
        step_id: str,
        step_index: int,
        trigger_reason: str,
        error_type: str = "other",
        mi_calibration: dict[str, Any] | None = None,
    ) -> AnalysisResult:
        """Run MI and skill guidance on the online-gate action, without a locator."""
        return self.analyze_frozen_location(
            trajectory_path,
            error_step_id=step_id,
            error_step_index=step_index,
            locator_reason=trigger_reason,
            error_type=error_type,
            mi_calibration=mi_calibration,
            analysis_source="online_gate",
        )

    # Confidence threshold below which analyze() treats localization as "no credible error"
    NO_ERROR_CONFIDENCE_THRESHOLD: float = 0.25

    def analyze_candidates(
        self,
        trajectory_path: str,
        candidates: list[dict],
    ) -> "AnalysisResult":
        """
        Multi-candidate MI analysis pipeline (the correct usage of MI doc library).

        For each candidate produced by Phase-1 recall (4-6 steps with error_type):
          1. Select MI doc using the error type and the doc's applicability
             conditions against this task/step/action/observation
          2. Execute probes specified by that MI doc (probes_required)
          3. Run _run_analysis() with MI doc's analysis guide injected —
             so CA knows HOW to interpret the computed metrics for that error type
          4. Check significance → get mechanistic explanation + confidence

        Rank candidates by:  is_significant × (0.6 × mi_confidence + 0.4 × locator_confidence)

        Return AnalysisResult for the top-ranked candidate.
        The tracer_mistake_reason is set so generate_act_feedback can use it.

        Args:
            trajectory_path: path to JSONL trajectory file
            candidates: list of dicts, each with fields:
                step_id: str
                step_index: int
                reason: str           (locator's explanation)
                error_type: str       (canonical error type from Phase-1)
                confidence: float     (locator confidence 0-1)
        """
        if not candidates:
            raise ValueError("analyze_candidates requires at least one candidate")

        meta, steps = TrajectoryRecorder.load(trajectory_path)
        if self._skill_retrieval_top_k and self._frozen_skill_retriever is None:
            raise RuntimeError(
                "formal L1 requires a frozen FAISS diagnostic-skill retriever"
            )
        per_candidate: list[dict] = []

        for cand in candidates:
            step_id = cand.get("step_id") or cand.get("mistake_step_id", "")
            if not step_id:
                continue
            error_type = (cand.get("error_type") or cand.get("error_type_hint") or "other") or "other"
            locator_conf = float(cand.get("confidence", 0.5))
            locator_reason = cand.get("reason") or cand.get("mistake_reason", "")

            try:
                candidate_step = next(
                    (step for step in steps if getattr(step, "step_id", None) == step_id),
                    None,
                )
                step_index = int(
                    cand.get("step_index")
                    or getattr(candidate_step, "step_index", -1)
                    or -1
                )
                scenario_text = "\n".join((
                    f"task={meta.task_description}",
                    f"step_index={step_index}",
                    f"action_type={getattr(candidate_step, 'action_type', '')}",
                    f"action={getattr(candidate_step, 'action_content', '')}",
                    f"observation={getattr(candidate_step, 'observation', '')}",
                    f"locator_reason={locator_reason}",
                ))
                # Step 1: retrieve frozen diagnostic experience for this
                # candidate, rather than sharing one query across all 4--6
                # candidates.  This preserves the L1 definition: each proposed
                # error location/type is independently grounded by its own
                # current action, observation, and locator reason.
                retrieved_skills = []
                skill_context = ""
                if self._skill_retrieval_top_k:
                    retrieval_query = "\n".join((
                        f"Task: {meta.task_description}",
                        f"Candidate step: {step_index}",
                        f"Candidate error type: {error_type}",
                        f"Locator reason: {locator_reason}",
                        f"Action type: {getattr(candidate_step, 'action_type', '')}",
                        f"Action: {getattr(candidate_step, 'action_content', '')}",
                        f"Observation: {getattr(candidate_step, 'observation', '')}",
                    ))
                    try:
                        retrieved_skills = self._frozen_skill_retriever.retrieve(
                            retrieval_query, top_k=self._skill_retrieval_top_k
                        )
                    except Exception as skill_exc:
                        raise RuntimeError(
                            "SKILL_RETRIEVAL_INFRASTRUCTURE: frozen FAISS "
                            f"retrieval failed for candidate step {step_index}: "
                            f"{skill_exc}"
                        ) from skill_exc
                    if len(retrieved_skills) != self._skill_retrieval_top_k:
                        raise RuntimeError(
                            "formal L1 requires exactly three retrieved frozen "
                            "diagnostic skills per candidate; "
                            f"got {len(retrieved_skills)} for step {step_index}"
                        )
                    skill_context = self._frozen_skill_retriever.format_for_ca(
                        retrieved_skills
                    )
                    logger.info(
                        "formal L1 candidate step=%s FAISS skills: %s",
                        step_index,
                        ", ".join(
                            f"{row.skill.skill_id}:{row.cosine_similarity:.6f}"
                            for row in retrieved_skills
                        ),
                    )

                # Step 2: select one MI doc by error type and recorded
                # applicability/trigger conditions for this concrete candidate.
                mi_docs = self._mi_lib.select_for_context(
                    error_type,
                    scenario_text,
                    step_index=step_index,
                    max_cost=2,
                    max_results=1,
                )
                mi_analysis_guide = ""
                mi_doc_id = None
                mi_doc_applicability_score = 0.0
                if mi_docs:
                    card = mi_docs[0]
                    mi_doc_id = card.doc_id
                    mi_doc_applicability_score = self._mi_lib.applicability_score(
                        card, scenario_text, step_index=step_index
                    )
                    mi_analysis_guide = self._mi_lib.get_analysis_guide(card.doc_id)
                    logger.info(
                        "analyze_candidates: step %s error_type=%s → MI doc %s (%s) applicability=%.2f",
                        step_id[:8], error_type, mi_doc_id, card.method_name,
                        mi_doc_applicability_score,
                    )
                else:
                    logger.info(
                        "analyze_candidates: step %s error_type=%s → no MI doc matched",
                        step_id[:8], error_type,
                    )

                # Step 3: execute probes required by MI doc
                registered = {d["function"]["name"] for d in self.probes.get_tool_definitions()}
                if mi_docs:
                    probe_names = [p for p in mi_docs[0].probes_required if p in registered]
                else:
                    probe_names = self._select_probes_by_error_type(error_type, registered)
                if not probe_names:
                    probe_names = list(registered)
                probe_results = self._execute_probes(trajectory_path, step_id, probe_names)

                # Step 4: run analysis with MI doc guide injected
                similar = (
                    self.memory.retrieve_similar(meta.benchmark, trajectory_path, top_k=1)
                    if self.memory is not None
                    else []
                )
                contrastive_info = self._format_contrastive(similar, step_id, probe_results)
                analysis_report = self._run_analysis(
                    meta, steps, step_id,
                    probe_results, contrastive_info,
                    mi_analysis_guide=mi_analysis_guide,  # MI doc guide for THIS error_type
                    paper_idea="",
                    skill_context=skill_context,
                )

                # Step 5: check significance → mechanistic explanation + confidence
                significance = self._check_significance(analysis_report)

                per_candidate.append({
                    "step_id": step_id,
                    "step_index": step_index,
                    "error_type": error_type,
                    "locator_confidence": locator_conf,
                    "locator_reason": locator_reason,
                    "mi_doc_id": mi_doc_id,
                    "mi_doc_applicability_score": mi_doc_applicability_score,
                    "probe_results": probe_results,
                    "analysis_report": analysis_report,
                    "significance": significance,
                    "retrieved_skill_ids": [
                        row.skill.skill_id for row in retrieved_skills
                    ],
                    "retrieved_skill_scores": [
                        row.cosine_similarity for row in retrieved_skills
                    ],
                })
            except Exception as exc:
                if (
                    "MI_INFRASTRUCTURE:" in str(exc)
                    or "SKILL_RETRIEVAL_INFRASTRUCTURE:" in str(exc)
                ):
                    raise
                logger.warning("analyze_candidates: candidate step %s failed: %s", step_id[:8], exc)
                continue

        if not per_candidate:
            raise RuntimeError("analyze_candidates: all candidates failed MI analysis")

        # Rank: is_significant × (0.6 × mi_confidence + 0.4 × locator_confidence)
        def _score(r: dict) -> float:
            sig = r["significance"]
            is_sig = 1.0 if sig.get("is_significant") else 0.3
            mi_conf = float(sig.get("confidence") or 0.0)
            return is_sig * (0.6 * mi_conf + 0.4 * r["locator_confidence"])

        per_candidate.sort(key=_score, reverse=True)
        best = per_candidate[0]
        best_score = _score(best)

        logger.info(
            "analyze_candidates: selected step_idx=%s error_type=%s mi_doc=%s "
            "score=%.3f (from %d candidates)",
            best["step_index"], best["error_type"], best["mi_doc_id"],
            best_score, len(per_candidate),
        )

        sig = best["significance"]
        selected_error_type = sig.get("error_type")
        if not selected_error_type or selected_error_type == "other":
            selected_error_type = best["error_type"]
        predicted_step_id = sig.get("identified_step_id") or best["step_id"]
        mechanism_explanation = (
            sig.get("mechanism_explanation") or best["analysis_report"]
        )
        quantitative_evidence = sig.get("quantitative_evidence") or []

        candidate_audit = [
            {
                "step_id": row["step_id"],
                "step_index": row["step_index"],
                "error_type": row["error_type"],
                "mi_doc_id": row["mi_doc_id"],
                "mi_doc_applicability_score": row["mi_doc_applicability_score"],
                "locator_confidence": row["locator_confidence"],
                "mi_confidence": float(row["significance"].get("confidence") or 0.0),
                "is_significant": bool(row["significance"].get("is_significant")),
                "selection_score": _score(row),
                "retrieved_skill_ids": row["retrieved_skill_ids"],
                "retrieved_skill_scores": row["retrieved_skill_scores"],
                # Train-only calibration consumes candidate-level real logits
                # entropy. Formal result writers keep the complete evidence so
                # the selected root is a positive and other candidates are
                # auditable negatives; mock/approx evidence was rejected above.
                "probe_results": row["probe_results"],
            }
            for row in per_candidate
        ]
        return AnalysisResult(
            trajectory_id=meta.trajectory_id,
            error_step_id=best["step_id"],
            predicted_step_id=predicted_step_id,
            predicted_error_type=selected_error_type,
            mechanism_explanation=mechanism_explanation,
            quantitative_evidence=quantitative_evidence,
            confidence=float(sig.get("confidence") or best_score),
            skill_used=best["mi_doc_id"],
            skill_decision="MULTI_CANDIDATE",
            tracer_mistake_reason=best["locator_reason"],
            probe_results=best["probe_results"],
            retrieved_skill_ids=best["retrieved_skill_ids"],
            retrieved_skill_scores=best["retrieved_skill_scores"],
            mi_doc_ids=[
                row["mi_doc_id"] for row in per_candidate if row["mi_doc_id"]
            ],
            candidate_analyses=candidate_audit,
        )

    def analyze(self, trajectory_path: str,
                confidence_threshold: float | None = None) -> AnalysisResult:
        """
        Testing mode: locate error without ground truth.

        Returns AnalysisResult with no_error_detected=True when:
          - trajectory is already marked as successful
          - TracerV2 cannot locate a credible error step (empty step_id / index ≤ 0)
          - post-analysis confidence < confidence_threshold (default 0.25)

        Callers should skip rewind re-execution when no_error_detected is True.
        """
        _threshold = confidence_threshold if confidence_threshold is not None \
            else self.NO_ERROR_CONFIDENCE_THRESHOLD

        meta, steps = TrajectoryRecorder.load(trajectory_path)

        # Guard 1: 成功轨迹直接 pass，不做错误分析
        if meta.success is True:
            logger.info(
                "analyze: trajectory %s marked as success — skipping error analysis",
                meta.trajectory_id,
            )
            return AnalysisResult(
                trajectory_id=meta.trajectory_id,
                error_step_id="",
                predicted_step_id=None,
                predicted_error_type=None,
                mechanism_explanation="[no error] Trajectory marked as successful.",
                quantitative_evidence=[],
                confidence=0.0,
                skill_used=None,
                skill_decision=None,
                no_error_detected=True,
            )

        # GEP: scan task context for signals before analysis
        gep_signals: list[str] = []
        gep_matches = []
        if self.gep is not None:
            gep_signals = self.gep.scan(task_description=meta.task_description)
            gep_matches = self.gep.match(gep_signals)
            logger.debug("GEP analyze scan: %d signals, %d gene matches",
                         len(gep_signals), len(gep_matches))

        # Step 1: error attribution — TracerV2 LLM-based or keyword heuristic (ablation)
        if self._use_tracerv2:
            attribution: TracerAttribution = self._tracer.locate(meta, steps)
            logger.info(
                "TracerV2 attribution: task=%s step=%d reason=%s",
                meta.task_id, attribution.mistake_step_index,
                attribution.mistake_reason[:100],
            )
        else:
            # Ablation mode: keyword heuristic (_preliminary_locate)
            heuristic_step_id = self._preliminary_locate(meta, steps)
            heuristic_step = next(
                (s for s in steps if s.step_id == heuristic_step_id), None
            )
            attribution = TracerAttribution(
                mistake_step_id=heuristic_step_id,
                mistake_step_index=heuristic_step.step_index if heuristic_step else 0,
                mistake_agent="act_agent",
                mistake_reason="[keyword heuristic] error keyword found in observation",
            )
            logger.info(
                "Keyword heuristic attribution (ablation): task=%s step=%d",
                meta.task_id, attribution.mistake_step_index,
            )

        # Guard 2: localization 返回空步骤 → 认为无可信错误，pass
        if not attribution.mistake_step_id or attribution.mistake_step_index <= 0:
            logger.info(
                "analyze: no credible error step located for %s (step_id=%r, idx=%d) — pass",
                meta.task_id, attribution.mistake_step_id, attribution.mistake_step_index,
            )
            return AnalysisResult(
                trajectory_id=meta.trajectory_id,
                error_step_id="",
                predicted_step_id=None,
                predicted_error_type=None,
                mechanism_explanation=(
                    "[no error] TracerV2 could not locate a credible error step. "
                    f"reason={attribution.mistake_reason[:120]}"
                ),
                quantitative_evidence=[],
                confidence=0.0,
                skill_used=None,
                skill_decision=None,
                no_error_detected=True,
            )

        with PhaseLogger("evaluation", self.log_dir, meta.trajectory_id) as phase_log:
            # Infer error_type from TracerV2 reason text so MI method library
            # can select appropriate probes even without ground truth labels.
            inferred_error_type = self._infer_error_type_from_reason(
                attribution.mistake_reason
            )
            phase_log.log("tracerv2_attribution", {
                "mistake_step_index": attribution.mistake_step_index,
                "mistake_step_id": attribution.mistake_step_id,
                "mistake_reason": attribution.mistake_reason,
                "inferred_error_type": inferred_error_type,
                "use_tracerv2": self._use_tracerv2,
            })
            result = self._run_analysis_loop(
                trajectory_path, meta.trajectory_id, attribution.mistake_step_id,
                ground_truth_step_id=None,
                ground_truth_error_type=inferred_error_type,
                phase_log=phase_log,
                training_mode=False,
            )
            # Attach tracerv2 reason to result so generate_act_feedback can use it
            result.tracer_mistake_reason = attribution.mistake_reason

            # Guard 3: 分析后置信度过低 → no_error_detected
            if result.confidence < _threshold and result.predicted_step_id is None:
                result.no_error_detected = True
                logger.info(
                    "analyze: post-analysis confidence %.2f < threshold %.2f for %s — no_error_detected",
                    result.confidence, _threshold, meta.task_id,
                )

            # GEP: record event after testing-mode analysis
            if self.gep is not None:
                outcome = "success" if result.predicted_step_id else "failed"
                if gep_matches:
                    matched_gene = gep_matches[0].gene
                    self.gep.record(
                        gene_asset_id=matched_gene.asset_id,
                        signals_matched=gep_signals,
                        task_id=meta.task_id,
                        outcome_status=outcome,
                        error_type=result.predicted_error_type,
                    )
                    self.gep.maybe_evolve(matched_gene)
                else:
                    self.gep.record_no_match(gep_signals, meta.task_id, outcome,
                                             error_type=result.predicted_error_type)

            return result

    def _run_analysis_loop(
        self,
        trajectory_path: str,
        trajectory_id: str,
        target_step_id: str,
        ground_truth_step_id: str | None,
        ground_truth_error_type: str | None,
        phase_log: PhaseLogger,
        training_mode: bool,
        research_mode: bool = False,
        external_knowledge: str = "",
    ) -> AnalysisResult:
        """Shared analysis loop for both training and testing modes."""
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        skills_index = self.skills.get_index_content(level=1)

        # When ground_truth_error_type is "other"/None, infer from step context using MI library
        # so the MI analysis guide and probe selection are meaningful rather than exploratory.
        effective_error_type = ground_truth_error_type
        if not effective_error_type or effective_error_type == "other":
            step_context_for_infer = self._get_step_context(steps, target_step_id)
            inferred = self._infer_error_type_from_reason(step_context_for_infer)
            if inferred and inferred != "other":
                effective_error_type = inferred
                logger.info(
                    "error_type inferred from step context: '%s' → '%s' (ground_truth was '%s')",
                    ground_truth_error_type, inferred, ground_truth_error_type,
                )
                phase_log.log("error_type_inferred", {
                    "ground_truth": ground_truth_error_type,
                    "inferred": inferred,
                })

        for attempt in range(1, self.MAX_SKILL_ATTEMPTS + 1):
            phase_log.log("attempt_start", {"attempt": attempt})

            # Step A: Check skill applicability
            step_context = self._get_step_context(steps, target_step_id)
            check_result = self._check_skill_applicability(
                meta, step_context, skills_index,
                error_type=effective_error_type,
            )
            phase_log.log("skill_check", {"decision": check_result["decision"],
                                           "skill_id": check_result.get("applicable_skill_id")})

            # Step B: Execute analysis — probe selection driven by MI method library
            # Only supervised skill induction expands its diagnostic evidence.
            # Formal held-out evaluation remains frozen/read-only.  The local
            # MI paper library itself uses progressive disclosure (abstracts,
            # then at most two method sections selected by the CA).
            paper_idea = (
                self._search_and_get_idea(step_context)
                if research_mode
                else ""
            )
            if check_result["decision"] == "NOPE" and check_result.get("applicable_skill_id"):
                # Existing skill specifies which probes to run
                skill = self.skills.get_skill(check_result["applicable_skill_id"])
                registered = {d["function"]["name"] for d in self.probes.get_tool_definitions()}
                raw_calls = skill.tool_calls if skill else []
                valid_calls = [t for t in raw_calls if t in registered]
                # Fall back to MI method library selection if skill has no tool_calls
                if not valid_calls:
                    valid_calls = self._select_probes_by_error_type(
                        effective_error_type, registered
                    )
                probe_results = self._execute_probes(trajectory_path, target_step_id, valid_calls)
            else:
                # UPDATE or ADD: use MI method library to select probes by effective error_type
                # Select probes by type without adding paper text.
                probe_results = self._execute_probes_from_idea(
                    trajectory_path, target_step_id, paper_idea,
                    error_type=effective_error_type,
                )

            # Contrastive memory comparison
            similar = (
                self.memory.retrieve_similar(meta.benchmark, trajectory_path, top_k=2)
                if self.memory is not None
                else []
            )
            contrastive_info = self._format_contrastive(similar, target_step_id, probe_results)
            if external_knowledge:
                contrastive_info = (
                    "Frozen successful L1 experience (external knowledge; not a label):\n"
                    f"{external_knowledge}\n\n{contrastive_info}"
                )

            # Fetch MI Doc Library analysis guide (thresholds + interpretation rules)
            # No inferred guide is added for a missing error type.
            mi_analysis_guide = self._get_mi_analysis_guide(ground_truth_error_type)

            # Step C: Significance self-check
            analysis_report = self._run_analysis(
                meta, steps, target_step_id, probe_results, contrastive_info,
                mi_analysis_guide=mi_analysis_guide,
                paper_idea=paper_idea,
            )
            significance = self._check_significance(analysis_report)
            phase_log.log("significance_check", {
                "is_significant": significance["is_significant"],
                "identified_step": significance.get("identified_step_id"),
                "error_type": significance.get("error_type"),
                "confidence": significance.get("confidence"),
            })

            if not significance["is_significant"]:
                continue

            # The candidate step is already explicit in the trajectory prompt
            # and was selected by the upstream locator.  GPT-OSS can still emit
            # a JSON null for identified_step_id while declaring the diagnosis
            # significant.  Preserve that known candidate instead of sending a
            # null step to the supervised judge (or formal read-only result).
            if training_mode and ground_truth_step_id:
                reported_step_id = significance.get("identified_step_id")
                identified_step_id = _normalize_supervised_candidate_step_id(
                    reported_step_id,
                    target_step_id,
                    {str(step.step_id) for step in steps},
                )
                if str(reported_step_id or "").strip() != identified_step_id:
                    logger.warning(
                        "normalized supervised CA step reference %r to selected "
                        "candidate %s",
                        reported_step_id,
                        identified_step_id,
                    )
            else:
                identified_step_id = (
                    significance.get("identified_step_id") or target_step_id
                )

            # Step D: Judge evaluation (training mode only)
            if training_mode and ground_truth_step_id:
                judge_result = self.judge.evaluate(
                    predicted_step_id=identified_step_id,
                    predicted_error_type=significance.get("error_type", "other"),
                    mechanism_explanation=significance.get("mechanism_explanation", ""),
                    quantitative_evidence=significance.get("quantitative_evidence", []),
                    ground_truth_step_id=ground_truth_step_id,
                    ground_truth_error_type=ground_truth_error_type or "",
                )
                phase_log.log("judge_result", {"correct": judge_result.correct,
                                                "score": judge_result.score})

                if judge_result.correct:
                    # Return a proposed action only.  Persisting it here used to
                    # let a correct diagnosis contaminate the library even when
                    # the subsequent Act recovery failed.  The sole write
                    # boundary is commit_training_outcome(recovered=True).
                    return AnalysisResult(
                        trajectory_id=trajectory_id,
                        error_step_id=target_step_id,
                        predicted_step_id=identified_step_id,
                        predicted_error_type=significance.get("error_type"),
                        mechanism_explanation=significance.get("mechanism_explanation", ""),
                        quantitative_evidence=significance.get("quantitative_evidence", []),
                        confidence=significance.get("confidence", 0.0),
                        skill_used=check_result.get("applicable_skill_id"),
                        skill_decision=check_result["decision"],
                        skill_reasoning=check_result.get("reasoning", ""),
                        judge_correct=True,
                        judge_score=judge_result.score,
                        judge_feedback=judge_result.feedback,
                        probe_results=probe_results,
                    )
                # Judge said incorrect; continue to next attempt
            else:
                # Testing mode: no judge, return best analysis
                return AnalysisResult(
                    trajectory_id=trajectory_id,
                    error_step_id=target_step_id,
                    predicted_step_id=identified_step_id,
                    predicted_error_type=significance.get("error_type"),
                    mechanism_explanation=significance.get("mechanism_explanation", ""),
                    quantitative_evidence=significance.get("quantitative_evidence", []),
                    confidence=significance.get("confidence", 0.0),
                    skill_used=check_result.get("applicable_skill_id"),
                    skill_decision=check_result["decision"],
                    skill_reasoning=check_result.get("reasoning", ""),
                    probe_results=probe_results,
                )

        # Failed all attempts
        return AnalysisResult(
            trajectory_id=trajectory_id,
            error_step_id=target_step_id,
            predicted_step_id=None,
            predicted_error_type=None,
            mechanism_explanation="Analysis exhausted all attempts without success",
            quantitative_evidence=[],
            confidence=0.0,
            skill_used=None,
            skill_decision="FAILED",
            judge_correct=False,
        )

    def commit_training_outcome(
        self,
        analysis: AnalysisResult,
        *,
        recovered: bool,
        observation: str = "",
        source_case: dict[str, Any] | None = None,
    ) -> str:
        """Commit a proposed analysis skill after supervised recovery succeeds.

        Analysis is intentionally read-only before Act re-execution.  This is
        the training transaction boundary: capability-bounded or still-failing
        cases cannot pollute the library, while a recovered case applies the
        proposed NOPE/UPDATE/ADD action and records successful usage.
        """
        if not recovered or analysis.skill_decision in {None, "FAILED"}:
            return "SKIP"

        decision = str(analysis.skill_decision)
        skill_id = analysis.skill_used
        report = analysis.mechanism_explanation.strip()
        if observation:
            report = f"{report}\n\nRecovery evidence: {observation.strip()}"

        from mirca.critical_agent.verified_support import overlap,support
        if not source_case or not source_case.get("task_id") or source_case.get("training_event")!="official_ca_recovery":
            raise ValueError("skill changes require verified training evidence")
        existing=self.skills.get_skill(skill_id) if skill_id else None
        if not existing:
            existing=next((s for s in self.skills.list_skills() if s.skill_id!="skill_feedback_summary"
                    and overlap(analysis.mechanism_explanation,s.analysis_procedure)>.70),None)
            if existing:
                decision,skill_id="NOPE",existing.skill_id
        if existing and (decision=="NOPE" or overlap(analysis.mechanism_explanation,existing.analysis_procedure)>.70):
            self.skills.nope(skill_id,report[:700],source_case=source_case)
            self.skills.record_usage(skill_id,True)
            return "NOPE"
        if decision=="UPDATE" and existing:
            if not {row["task_id"] for row in existing.source_cases} - {source_case["task_id"]}:
                return "SKIP"
            prompt=load_prompt("§CA-SKILL-UPDATE-01",skill_name=existing.name,
                analysis_report=report[:2500],new_observations=(
                    f"Existing procedure: {existing.analysis_procedure}\n"
                    f"Existing criteria: {existing.success_criteria}\n"
                    f"New verified evidence: {analysis.mechanism_explanation[:1300]}"))
            response=self._client.chat.completions.create(model=self.config["model"],
                messages=[{"role":"user","content":prompt}],temperature=0.0,
                max_tokens=2048,response_format={"type":"json_object"})
            values=_extract_json(_message_text(response.choices[0].message) or "{}")
            if values.get("update_type")=="NOPE":
                self.skills.nope(skill_id,report[:700],source_case=source_case)
                self.skills.record_usage(skill_id,True)
                return "NOPE"
            if values.get("update_type")!="UPDATE" or any(not isinstance(values.get(k),str) or not values[k].strip()
                for k in ("updated_description","updated_success_criteria","change_summary")):
                raise ValueError("invalid UPDATE. Prior version retained")
            self.skills.update(skill_id,values["updated_description"],values["updated_success_criteria"],
                change_summary=values["change_summary"],source_case=source_case)
            self.skills.record_usage(skill_id,True)
            return "UPDATE"
        if decision=="ADD":
            category=analysis.predicted_error_type or "other"
            with support(self.skills,"analysis/"+category,report[:2000],source_case) as rows:
                if not rows:
                    return "PENDING"
                details={"decision":"ADD","applicable_skill_id":None,
                    "reasoning":analysis.skill_reasoning,"triggered_by_error_type":category}
                data=self._summarize_new_skill(details,"\nIndependent verified recovery:\n".join(x["text"] for x in rows))
                if not data:
                    raise ValueError("no usable skill from ADD")
                match=next((s for s in self.skills.list_skills() if s.skill_id!="skill_feedback_summary"
                            and overlap(str(data.get("analysis_procedure","")),s.analysis_procedure)>.70),None)
                skill=match or self.skills.add(data,source_case=rows[0]["source"])
                for row in rows if match else rows[1:]:
                    self.skills.nope(skill.skill_id,row["text"][:500],source_case=row["source"])
                self.skills.record_usage(skill.skill_id,True)
                return "NOPE" if match else "ADD"
        return "SKIP"

    def _check_skill_applicability(
        self, meta, step_context: str, skills_index: str,
        error_type: str | None = None,
    ) -> dict:
        # Hardcoded pre-check: if the behavioral error_type is not covered by any
        # existing skill's applicable_error_types, force ADD without calling the LLM.
        # This prevents the persistent NOPE bias when a skill covers Python exception
        # names (ImportError, …) but the labelled error_type is a behavioral category
        # (wrong_tool_call, incomplete_plan, …).
        if error_type and not self.skills.covers_error_type(error_type):
            logger.info(
                "force ADD: behavioral error_type '%s' not covered by any existing skill",
                error_type,
            )
            return {
                "decision": "ADD",
                "applicable_skill_id": None,
                "reasoning": (
                    f"Behavioral error type '{error_type}' is not covered by any "
                    "existing diagnostic skill — creating a new one."
                ),
                "triggered_by_error_type": error_type,
            }

        # Phase 1: 用 level 1（ID+类型摘要）让 LLM 初步筛选候选 skill
        prompt = load_prompt(
            "§CA-SKILL-CHECK-01",
            task_type=meta.benchmark,
            failure_observation=step_context[:300],
            step_context=step_context,
            skills_index_content=skills_index,
        )
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[{"role": "user", "content": prompt}],
            # GPT-OSS counts hidden reasoning against max_tokens.  A 512-token
            # budget intermittently ended before the required JSON object.
            max_tokens=1024,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if _missing_qwen_final_content(
            self.config["model"], response.choices[0].message
        ):
            logger.warning(
                "skill-applicability response had reasoning but no final content; "
                "retrying once with Qwen thinking disabled"
            )
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
                temperature=0.0,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        raw = _message_text(response.choices[0].message) or "{}"
        data = _extract_json(raw)
        if not data:
            return {"decision": "ADD", "applicable_skill_id": None, "reasoning": "parse error"}

        # NOPE/UPDATE require a concrete existing skill. Qwen occasionally
        # uses NOPE to mean "none applies" and emits a null ID; without this
        # contract check a valid recovered-case transaction cannot commit.
        decision = str(data.get("decision") or "").upper()
        candidate_id = data.get("applicable_skill_id")
        if decision in {"NOPE", "UPDATE"} and (
            not candidate_id or self.skills.get_skill(str(candidate_id)) is None
        ):
            logger.warning(
                "invalid skill applicability decision %s without an existing "
                "skill ID; normalizing to ADD",
                decision,
            )
            data["decision"] = "ADD"
            data["applicable_skill_id"] = None
            data["reasoning"] = (
                str(data.get("reasoning") or "")
                + " [protocol normalization: no existing skill was identified]"
            ).strip()

        # Phase 2: 如果 LLM 选出了候选 skill，取 level 2（完整描述）再次确认
        # 这实现了"渐进式披露"——CA 先看摘要，按需获取全文后做最终决策。
        candidate_id = data.get("applicable_skill_id")
        if candidate_id and data.get("decision") == "NOPE":
            skill_full = self.skills.get_skill(candidate_id)
            if skill_full and skill_full.description:
                confirm_prompt = (
                    f"You previously identified skill '{candidate_id}' as potentially applicable.\n"
                    f"Here is its FULL description:\n\n"
                    f"Name: {skill_full.name}\n"
                    f"Description: {skill_full.description}\n"
                    f"Success criteria: {skill_full.success_criteria}\n"
                    f"Applicable error types: {skill_full.applicable_error_types}\n\n"
                    f"Current failure context:\n{step_context[:400]}\n\n"
                    f"Given the full skill details, confirm your decision:\n"
                    f"- NOPE: this skill fully covers the analysis needed\n"
                    f"- UPDATE: skill partially applies but needs refinement\n"
                    f"- ADD: this skill does not actually apply; create a new one\n\n"
                    f"Reply in JSON: {{\"decision\": \"NOPE\"|\"UPDATE\"|\"ADD\", "
                    f"\"applicable_skill_id\": \"{candidate_id}\" or null, "
                    f"\"reasoning\": \"...\"}}"
                )
                confirm_resp = self._client.chat.completions.create(
                    model=self.config["model"],
                    messages=[{"role": "user", "content": confirm_prompt}],
                    max_tokens=256,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                confirm_raw = _message_text(confirm_resp.choices[0].message) or "{}"
                confirm_data = _extract_json(confirm_raw)
                if confirm_data and confirm_data.get("decision"):
                    logger.info(
                        "Skill progressive disclosure: phase1=%s → phase2=%s (skill=%s)",
                        data.get("decision"), confirm_data.get("decision"), candidate_id,
                    )
                    return confirm_data

        return data

    def _execute_probes(
        self, trajectory_path: str, step_id: str, tool_calls: list[str]
    ) -> dict[str, Any]:
        from mirca.probes.validate import measure
        results = {}
        parallel = (
            os.environ.get("MIRCA_PARALLEL_MI_PROBES", "0").strip().lower()
            not in {"", "0", "false", "no"}
            and len(tool_calls) > 1
            and len(set(tool_calls)) == len(tool_calls)
        )
        if parallel:
            # Every probe receives the same frozen trajectory/step and talks to
            # an independent endpoint (attention, hidden state, or logits).
            # Submit together, but consume in the original tool-call order so
            # evidence serialization and fail-closed behavior stay stable.
            logger.info(
                "Executing %d independent MI probes concurrently for step %s",
                len(tool_calls), step_id,
            )
            with ThreadPoolExecutor(
                max_workers=min(3, len(tool_calls)),
                thread_name_prefix="mirca-mi-probe",
            ) as pool:
                futures = [
                    pool.submit(measure, self.probes.call, name, step_id, trajectory_path)
                    for name in tool_calls
                ]
                probe_outputs = [future.result() for future in futures]
        else:
            probe_outputs = [
                measure(self.probes.call,name, step_id, trajectory_path)
                for name in tool_calls
            ]

        for tool_name, result in zip(tool_calls, probe_outputs):
            if not result.success:
                raise RuntimeError(
                    f"MI_INFRASTRUCTURE: {tool_name} unavailable at step {step_id}: "
                    f"{result.error}"
                )
            # Hash-derived mock values are useful for unit tests and UI smoke
            # tests, but are not mechanistic evidence.  They must never enter
            # training or formal L2/L3.  "Ignore and continue" is not fail
            # closed because the CA can still emit a conclusion with no real
            # internal signal, so reject the entire case instead.
            if result.metrics.get("_mock") is True:
                raise RuntimeError(
                    f"MI_INFRASTRUCTURE: mock {tool_name} signal rejected at "
                    f"step {step_id}; direct model-internal evidence is required"
                )
            if result.metrics.get("_approx") is True:
                raise RuntimeError(
                    f"MI_INFRASTRUCTURE: approximate {tool_name} signal rejected at "
                    f"step {step_id}; direct model-internal evidence is required"
                )
            results[tool_name] = result.metrics
        return results

    def _infer_error_type_from_reason(self, reason: str) -> str | None:
        """Infer error_type from TracerV2 mistake_reason text.

        Uses LLM classifier (primary) with keyword matching as fallback.
        """
        config = getattr(self, "config", {}) or {}
        return self._mi_lib.infer_error_type(
            reason,
            llm_client=getattr(self, "_client", None),
            model=config.get("model"),
        )

    def _select_probes_by_error_type(
        self, error_type: str | None, registered: set[str]
    ) -> list[str]:
        """Select probes via MIDocLibrary, filtered to registered tools."""
        probes = self._mi_lib.get_probes(error_type, max_cost=2)
        selected = [p for p in probes if p in registered]
        if selected:
            logger.debug(
                "MI doc library: error_type=%s → probes=%s", error_type, selected
            )
            return selected
        logger.debug("MI doc library: no match for error_type=%r → running all probes", error_type)
        return list(registered)

    def _get_mi_analysis_guide(self, error_type: str | None) -> str:
        """Return structured analysis guide from MI Doc Library for inclusion in CA prompt."""
        docs = self._mi_lib.select(error_type, max_cost=2, max_results=1)
        if not docs:
            return ""
        card = docs[0]
        return (
            f"\n\n## MI Doc Library 分析指南 [{card.doc_id}: {card.method_name}]\n"
            f"{self._mi_lib.get_analysis_guide(card.doc_id)}"
        )

    def _build_mi_feedback(
        self,
        error_type: str | None,
        probe_results: dict[str, Any],
        **extra_vars: Any,
    ) -> str:
        """Build Act Agent feedback string using MI Doc Library feedback template.

        Normalizes probe field names to match template placeholders and computes
        derived metrics (tvc_pattern, concentration_ratio, drift_score, ratio, etc.)
        so templates can be rendered without missing-variable gaps.
        """
        docs = self._mi_lib.select(error_type, max_cost=2, max_results=1)
        if not docs:
            return ""
        card = docs[0]

        # Flatten probe_results (nested dicts) into a single var dict
        vars_from_probes: dict[str, Any] = {**extra_vars}
        for result in probe_results.values():
            if isinstance(result, dict):
                vars_from_probes.update(result)

        # ── Field name normalization ──────────────────────────────────────────
        # Probe returns `logits_entropy`; templates use `entropy`
        if "logits_entropy" in vars_from_probes and "entropy" not in vars_from_probes:
            vars_from_probes["entropy"] = vars_from_probes["logits_entropy"]
        # Probe returns `attention_to_goal`; GD/CI templates use `goal_attention_ratio`
        if "attention_to_goal" in vars_from_probes and "goal_attention_ratio" not in vars_from_probes:
            vars_from_probes["goal_attention_ratio"] = vars_from_probes["attention_to_goal"]
        # Probe returns `attention_to_last_tool`; GD/CI templates use `recent_obs_attention_ratio`
        if "attention_to_last_tool" in vars_from_probes and "recent_obs_attention_ratio" not in vars_from_probes:
            vars_from_probes["recent_obs_attention_ratio"] = vars_from_probes["attention_to_last_tool"]

        # ── Derived metrics ───────────────────────────────────────────────────
        top1 = vars_from_probes.get("top1_prob", 0.0)
        entropy = vars_from_probes.get("entropy", vars_from_probes.get("logits_entropy", 1.0))

        # tvc_pattern: classify logits concentration (used by EC-01, OH-01, RC-01, CI-01)
        if "tvc_pattern" not in vars_from_probes:
            if top1 > 0.90 and entropy < 0.5:
                vars_from_probes["tvc_pattern"] = "locked"
            elif top1 > 0.70:
                vars_from_probes["tvc_pattern"] = "focused"
            elif top1 < 0.30:
                vars_from_probes["tvc_pattern"] = "uniform"
            else:
                vars_from_probes["tvc_pattern"] = "scattered"

        # concentration_ratio: OH-01 uses this to quantify over-confidence
        if "concentration_ratio" not in vars_from_probes:
            top10 = vars_from_probes.get("top5_prob", top1)  # approximate with top5
            vars_from_probes["concentration_ratio"] = top1 / (top10 / 10 + 0.001)

        # ratio: GD-01 uses recent_obs / goal attention ratio
        if "ratio" not in vars_from_probes:
            goal_attn = vars_from_probes.get("goal_attention_ratio", 0.0)
            recent_attn = vars_from_probes.get("recent_obs_attention_ratio", 0.0)
            if goal_attn > 0:
                vars_from_probes["ratio"] = round(recent_attn / goal_attn, 1)
            else:
                vars_from_probes["ratio"] = "N/A"

        # drift_score: GD-01 uses this; without historical baseline default to ratio-based estimate
        if "drift_score" not in vars_from_probes:
            goal_attn = vars_from_probes.get("goal_attention_ratio", 0.0)
            # Heuristic baseline: healthy tasks have goal_attention ~0.10
            baseline = 0.10
            vars_from_probes["drift_score"] = max(0.0, round(1.0 - goal_attn / baseline, 2))

        return self._mi_lib.render_feedback(card.doc_id, **vars_from_probes)

    def _execute_probes_from_idea(
        self,
        trajectory_path: str,
        step_id: str,
        idea: str,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Execute probes selected by MI method library (error_type-driven).

        When error_type is known, selects mandatory + optional probes from the
        MI method mapping table (docs/mi_method_library_design.md §2) instead
        of blindly running all probes.
        """
        registered = {d["function"]["name"] for d in self.probes.get_tool_definitions()}
        selected = self._select_probes_by_error_type(error_type, registered)
        return self._execute_probes(trajectory_path, step_id, selected)

    def _get_paper_idea_from_mi_doc(self, error_type: str | None) -> str:
        """Extract compact paper reference + method summary from MI doc cards.

        Replaces _search_and_get_idea(): instead of searching the 128-paper KB and
        fetching full method.md text, we pull the paper citation and key method info
        directly from the already-selected MI doc card for this error_type.
        Returns 3 fields per card: paper ref, what problem it targets, how to use metrics.
        """
        # max_cost=2: paper_idea only reads text, no probe execution cost
        docs = self._mi_lib.select(error_type, max_cost=2, max_results=2)
        if not docs:
            return ""
        parts = []
        for card in docs:
            paper_ref = card.paper or ""
            method_name = card.method_name or ""
            goal = (card.goal or "").strip()[:300]
            # First 350 chars of analysis_steps covers the key metric fields
            steps_snippet = (card.analysis_steps or "").strip()[:350].rstrip()
            parts.append(
                f"**{method_name}**\n"
                f"论文来源: {paper_ref}\n"
                f"针对问题: {goal}\n"
                f"关键分析步骤（指标用法）:\n{steps_snippet}"
            )
        return "MI研究依据（来自MI Doc Library）:\n\n" + "\n\n---\n\n".join(parts)

    def _search_and_get_idea(self, step_context: str) -> str:
        """两阶段论文渐进式披露：先展示 abstract，按需获取 intro+method。

        Phase 1: 搜索返回 title + abstract snippet（level 1）
        Phase 2: 询问 LLM 是否需要任一论文的完整方法章节；若需要则拉取（level 2）
        """
        papers = self.knowledge_base.search(step_context, top_k=3)
        if not papers:
            return "No relevant papers found; use exploratory analysis."

        # Phase 1: title + abstract（level 1）
        idea_parts = [f"- [{p.paper_id}] {p.title}: {p.abstract_snippet[:200]}"
                      for p in papers]
        level1_text = "Relevant MI research (abstracts):\n" + "\n".join(idea_parts)

        # Phase 2: 询问 LLM 是否需要某篇论文的完整 method 章节
        # Only run Phase 2 when we have budget headroom; cap each method at 400 chars max.
        _method_char_limit = 400  # per paper, tight budget to stay within _BUDGET_PAPER_CHARS
        decide_prompt = (
            f"You are analyzing an AI agent failure. Here are relevant MI papers (abstracts only):\n\n"
            f"{level1_text}\n\n"
            f"Failure context:\n{step_context[:300]}\n\n"
            f"Do any of these papers contain a method directly applicable to analyzing this failure?\n"
            f"If yes, reply with the paper_id(s) to retrieve (comma-separated), otherwise reply 'none'.\n"
            f"Reply with ONLY paper_id(s) or 'none', no other text."
        )
        try:
            decide_resp = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[{"role": "user", "content": decide_prompt}],
                max_tokens=64,
                temperature=0.0,
            )
            decision = _strip_thinking(
                _message_text(decide_resp.choices[0].message) or "none"
            ).strip()
            if decision != "none":
                # Qwen may still add prose around IDs.  Only accept exact IDs
                # from the retrieved level-1 set; never pass model reasoning
                # text to the filesystem-backed paper lookup.
                allowed_ids = {paper.paper_id for paper in papers}
                requested_ids = [
                    paper_id
                    for paper_id in allowed_ids
                    if re.search(
                        rf"(?<![A-Za-z0-9_.-]){re.escape(paper_id)}(?![A-Za-z0-9_.-])",
                        decision,
                    )
                ]
                method_parts = []
                for pid in requested_ids[:2]:  # 最多获取 2 篇 method
                    try:
                        method_text = self.knowledge_base.get_method(pid)
                        if method_text:
                            method_parts.append(
                                f"[{pid}] Method:\n{method_text[:_method_char_limit]}"
                            )
                            logger.info("Progressive disclosure: fetched method for paper %s (%d chars)",
                                        pid, min(len(method_text), _method_char_limit))
                    except Exception:
                        pass
                if method_parts:
                    combined = level1_text + "\n\nDetailed methods (fetched on demand):\n" + "\n\n".join(method_parts)
                    # Respect overall paper idea budget
                    return combined[:self._BUDGET_PAPER_CHARS]
        except Exception:
            pass  # Phase 2 failure is non-fatal; fall back to level 1

        return level1_text

    @staticmethod
    def _tag_obs_snippet(obs: str | None, max_len: int = 150) -> str:
        """Fix 2: 截断日志打标签，避免 LLM 将截断末尾误读为代码错误。"""
        if not obs:
            return ""
        raw = obs.strip()
        truncated = len(raw) > max_len
        snippet = raw[:max_len]
        if truncated:
            snippet += " [LOG_TRUNCATED — remainder omitted, NOT an error indicator]"
        return snippet

    # Context budget constants (chars; 4 chars ≈ 1 token)
    # Model has 32768 tokens; output budget=4096; system+prompt overhead≈2500; safety=1500
    # Available for content sections: (32768-4096-2500-1500)*4 ≈ 98688 chars
    _BUDGET_TRAJ_CHARS = 20000      # trajectory context (highest priority)
    _BUDGET_PROBE_CHARS = 6000      # probe results JSON
    _BUDGET_MI_GUIDE_CHARS = 5000   # MI doc library analysis guide
    _BUDGET_SKILL_CHARS = 9000       # frozen FAISS top-3 diagnostic skills
    _BUDGET_PAPER_CHARS = 3000      # paper idea (level1 abstracts + optional methods)
    _BUDGET_CONTRASTIVE_CHARS = 800 # contrastive comparison

    @staticmethod
    def _trim(text: str, max_chars: int, label: str = "") -> str:
        """Truncate text to max_chars with a visible marker. Logs when truncation happens."""
        if len(text) <= max_chars:
            return text
        if label:
            logger.debug("context budget: trimming %s from %d to %d chars", label, len(text), max_chars)
        return text[:max_chars] + f"\n[... {label} TRUNCATED to fit context budget ...]"

    def _run_analysis(self, meta, steps, target_step_id: str,
                      probe_results: dict, contrastive_info: str,
                      mi_analysis_guide: str = "",
                      paper_idea: str = "",
                      skill_context: str = "") -> str:
        probe_summary = json.dumps(probe_results, indent=2)

        # Build trajectory context: all steps up to +3 after target, then last 3 steps
        # This ensures the target step (root cause) is always visible with its context
        target_step = next((s for s in steps if s.step_id == target_step_id), None)
        target_idx = target_step.step_index if target_step else len(steps)
        traj_lines = []
        included = set()
        # Steps 1 to target+3 (root cause region)
        for s in steps:
            if s.step_index <= target_idx + 3:
                marker = " ◄ ROOT_CAUSE_STEP" if s.step_id == target_step_id else ""
                obs_snippet = self._tag_obs_snippet(s.observation, 150)
                traj_lines.append(
                    f"Step {s.step_index} [{s.action_type}]{marker}: {s.action_content[:120]}"
                    f" → obs: {obs_snippet}"
                )
                included.add(s.step_index)
        # Add ellipsis if steps were skipped
        if len(steps) > target_idx + 4:
            traj_lines.append(f"... ({len(steps) - target_idx - 3} more steps) ...")
            # Last 3 steps (final behavior)
            for s in steps[-3:]:
                if s.step_index not in included:
                    obs_snippet = self._tag_obs_snippet(s.observation, 100)
                    traj_lines.append(
                        f"Step {s.step_index} [{s.action_type}]: {s.action_content[:100]}"
                        f" → obs: {obs_snippet}"
                    )
        traj_context = "\n".join(traj_lines)

        # Apply section-wise budget limits to prevent context window overflow.
        # Sections trimmed in priority order: traj (highest) → probe → MI guide → paper → contrastive
        traj_context     = self._trim(traj_context,     self._BUDGET_TRAJ_CHARS,        "trajectory_context")
        probe_summary    = self._trim(probe_summary,    self._BUDGET_PROBE_CHARS,        "probe_summary")
        mi_analysis_guide = self._trim(mi_analysis_guide, self._BUDGET_MI_GUIDE_CHARS,  "mi_analysis_guide")
        skill_context    = self._trim(skill_context,    self._BUDGET_SKILL_CHARS,      "frozen_skill_context")
        paper_idea       = self._trim(paper_idea,       self._BUDGET_PAPER_CHARS,        "paper_idea")
        contrastive_info = self._trim(contrastive_info, self._BUDGET_CONTRASTIVE_CHARS,  "contrastive_info")

        prompt = load_prompt(
            "§CA-ANALYSIS-01",
            skill_name="exploratory analysis",
            skill_analysis_procedure="Use trajectory context, probe results, and contrastive information.",
            target_step_id=target_step_id,
        )
        # MI Doc Library guide provides thresholds and interpretation rules for probe metrics.
        # Must be included so CA can interpret raw numbers (e.g., attention_to_goal=0.65)
        # against domain-specific baselines rather than guessing.
        mi_guide_section = (
            f"\n\n## MI Doc Library 分析指南\n{mi_analysis_guide}"
            if mi_analysis_guide
            else ""
        )
        # Paper idea section: include MI paper references when available (within budget)
        paper_section = (
            f"\n\n## Relevant MI Research\n{paper_idea}"
            if paper_idea
            else ""
        )
        skill_section = (
            f"\n\n## Frozen train-derived diagnostic skills (FAISS cosine ranking)\n"
            f"Use these as applicable diagnostic procedures, not as ground-truth labels.\n"
            f"{skill_context}"
            if skill_context
            else ""
        )
        if meta.success is False:
            outcome_context = (
                "FAILED according to the official validator (metadata success=false). "
                "Treat any success claim written by the Act Agent inside the "
                "trajectory as an unverified self-assessment, not as the "
                "evaluation result."
            )
        else:
            outcome_context = "Use the trajectory metadata as the evaluation outcome."
        user_content = (
            f"{prompt}\n\n"
            f"Trajectory outcome: {outcome_context}\n\n"
            f"Trajectory context (last steps, target marked ◄):\n{traj_context}\n\n"
            f"Probe results:\n{probe_summary}{mi_guide_section}{skill_section}{paper_section}\n\n"
            f"Contrastive comparison:\n{contrastive_info}"
        )
        system_msg = load_prompt(
            "§CA-MAIN-01",
            task_description=meta.task_description,
            trajectory_summary=f"Task: {meta.task_id}, {meta.total_steps} steps",
        )
        total_input_chars = len(system_msg) + len(user_content)
        if total_input_chars > 96000:  # ≈ 24K tokens, warn before hitting limit
            logger.warning(
                "CA analysis prompt large: %d chars (≈%d tokens) for task %s",
                total_input_chars, total_input_chars // 4, meta.task_id,
            )
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_content},
            ],
            max_tokens=self.config.get("max_tokens", 4096),
            temperature=0.0,
        )
        if _missing_qwen_final_content(
            self.config["model"], response.choices[0].message
        ):
            logger.warning(
                "CA analysis response had reasoning but no final content; "
                "retrying once with Qwen thinking disabled"
            )
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=self.config.get("max_tokens", 4096),
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        return _message_text(response.choices[0].message)

    def _check_significance(self, analysis_report: str) -> dict:
        # Mechanism summaries are normally at the end of the report.  The old
        # 3,000-character prefix frequently kept only the metrics table and
        # discarded the behavioral diagnosis that this check must judge.
        if len(analysis_report) <= 8000:
            significance_input = analysis_report
        else:
            significance_input = (
                analysis_report[:2000]
                + "\n\n[... middle omitted; preserving final mechanism summary ...]\n\n"
                + analysis_report[-6000:]
            )
        logger.info(
            "significance context: report_chars=%d input_chars=%d strategy=%s",
            len(analysis_report),
            len(significance_input),
            "full" if len(analysis_report) <= 8000 else "head_2000_tail_6000",
        )
        logger.info(
            "significance report diagnostic: head=%r tail=%r",
            analysis_report[:600],
            analysis_report[-1200:],
        )
        prompt = load_prompt(
            "§CA-SIGNIFICANCE-01", analysis_report=significance_input
        )
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[{"role": "user", "content": prompt}],
            # GPT-OSS counts hidden reasoning against max_tokens.  Smaller
            # budgets intermittently ended before the required JSON object.
            max_tokens=2048,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if _missing_qwen_final_content(
            self.config["model"], response.choices[0].message
        ):
            logger.warning(
                "significance response had reasoning but no final content; "
                "retrying once with Qwen thinking disabled"
            )
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.0,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        raw = _message_text(response.choices[0].message) or "{}"
        logger.info("significance raw diagnostic: %r", raw[:2000])
        data = _extract_json(raw)
        return _normalize_significance_payload(data)

    def _summarize_new_skill(self, check_result: dict, analysis_report: str) -> dict | None:
        error_type_hint = check_result.get("triggered_by_error_type", "")
        error_type_note = (
            f"\nIMPORTANT: This skill was triggered for behavioral error type "
            f"'{error_type_hint}'. You MUST include '{error_type_hint}' in the "
            f"applicable_error_types list so future trajectories of the same type "
            f"are matched to this skill.\n"
            if error_type_hint else ""
        )
        prompt = load_prompt(
            "§CA-SKILL-ADD-01",
            analysis_report=analysis_report[:4200],
            key_insight=check_result.get("reasoning", "")[:500] + error_type_note,
            paper_references="",
        )
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[{"role": "user", "content": prompt}],
            # Leave room for GPT-OSS reasoning plus the required skill JSON.
            max_tokens=4096,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        if _missing_qwen_final_content(
            self.config["model"], response.choices[0].message
        ):
            logger.warning(
                "skill-summary response had reasoning but no final content; "
                "retrying once with Qwen thinking disabled"
            )
            response = self._client.chat.completions.create(
                model=self.config["model"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0.0,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        raw = _message_text(response.choices[0].message) or "{}"
        return _extract_json(raw) or None

    def generate_act_feedback(
        self,
        trajectory_path: str,
        analysis: "AnalysisResult",
        previous_attempts: list[dict] | None = None,
        test_failure_output: str | None = None,
        feedback_skill_content: str | None = None,
    ) -> str:
        """Generate a concrete code-level improvement instruction for the Act Agent.

        Uses ContrastiveMemory to retrieve similar successful trajectories and
        extract concrete code-level guidance (patch snippets), going beyond
        directional feedback ("go to file X") to implementational feedback
        ("change line Y to Z, similar to how task-N fixed it").

        Returns:
            Natural-language improvement instruction with optional code reference.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        target_step = next(
            (s for s in steps if s.step_id == analysis.error_step_id), None
        )
        if target_step is None and steps:
            target_step = steps[-1]

        error_step_index = target_step.step_index if target_step else "?"
        error_step_action = (target_step.action_content[:200] if target_step else "unknown")

        prev_text = ""
        if previous_attempts:
            lines = ["Previous feedback attempts that failed:"]
            for i, att in enumerate(previous_attempts, 1):
                lines.append(f"  Attempt {i}: {att.get('feedback','')[:150]}")
                lines.append(f"    Reflection: {att.get('reflection','(none)')[:120]}")
                if att.get("revised_guidance"):
                    lines.append(f"    Revised guidance: {att['revised_guidance'][:120]}")
            prev_text = "\n" + "\n".join(lines)

        # Feedback summary skill guidance (evolved via SkillManager across runs)
        skill_guide_text = ""
        if feedback_skill_content:
            skill_guide_text = (
                f"\n[Feedback quality guide from evolved skill library]\n"
                f"{feedback_skill_content[:400]}\n"
                f"Apply the above principles when writing your feedback below."
            )

        # Retrieve similar successful trajectories from ContrastiveMemory
        ref_text = ""
        diff_text = ""
        if self.memory is not None and analysis.skill_decision != "FROZEN_REDO_GUIDANCE":
            try:
                similar = self.memory.retrieve_similar(
                    task_type=meta.benchmark or "swebench_lite",
                    fail_trajectory_path=trajectory_path,
                    top_k=2,
                    require_patch=True,
                )
                if similar:
                    ref_lines = ["Reference: similar tasks solved successfully:"]
                    for entry in similar:
                        patch_snippet = entry.final_patch[:500] if entry.final_patch else ""
                        if patch_snippet:
                            ref_lines.append(
                                f"  {entry.task_id} (in {entry.key_steps[0].get('action_content','')[:60] if entry.key_steps else '?'}):\n"
                                f"  Patch:\n```diff\n{patch_snippet}\n```"
                            )
                    if len(ref_lines) > 1:
                        ref_text = "\n" + "\n".join(ref_lines)

                    # P1-4: 调用 compare_step_internals() 获取 probe 差异，注入 feedback
                    if similar and analysis.probe_results and analysis.error_step_id:
                        try:
                            diff = self.memory.compare_step_internals(
                                fail_step_id=analysis.error_step_id,
                                fail_internal_states={analysis.error_step_id: analysis.probe_results},
                                success_entry=similar[0],
                                success_step_index=target_step.step_index if target_step else 1,
                            )
                            diff_parts = []
                            if diff.attention_diff:
                                meaningful = {k: v for k, v in diff.attention_diff.items()
                                              if abs(v) > 0.05}
                                if meaningful:
                                    diff_parts.append(f"attention Δ: {meaningful}")
                            if diff.logits_diff:
                                meaningful = {k: v for k, v in diff.logits_diff.items()
                                              if abs(v) > 0.05}
                                if meaningful:
                                    diff_parts.append(f"logits Δ: {meaningful}")
                            if diff_parts:
                                diff_text = (
                                    "\n[Internal state diff vs. similar successful task]\n"
                                    + "; ".join(diff_parts)
                                    + "\n(Higher attention_to_goal in success suggests agent stayed "
                                      "more focused; higher logits_entropy suggests overconfidence.)"
                                )
                        except Exception:
                            pass  # diff computation is non-fatal
            except Exception:
                pass  # ContrastiveMemory retrieval failure is non-fatal

        # Fix 5: 环境配置盲区 — 检测真实缺依赖信号，切换到专用 prompt
        # 注意：只匹配"缺包/命令不存在"的精确信号，避免把代码 ImportError 误判为环境问题：
        #   - "ImportError: Failed to import test module" → 代码语法错误，NOT 环境问题
        #   - "ModuleNotFoundError: No module named 'x'" → 真实缺包 ✓
        _env_patterns = (
            "ModuleNotFoundError",           # Python 缺包，精确
            "No module named",               # ImportError/ModuleNotFoundError 子串
            "command not found",             # shell 命令缺失
            "not found in PATH",             # 另一种命令缺失表达
            "pip install",                   # 运行过 pip install（说明代理在处理环境）
            "Please install",                # 提示安装
            "cannot be installed",           # 安装失败
        )
        # Only check tracer_mistake_reason for env patterns.
        # mechanism_explanation describes the FULL trajectory (including later symptom steps
        # where the agent tried pip install), so it produces false positives for code bugs
        # whose trajectories happened to contain pip install attempts.
        # tracer_mistake_reason is the locator's short diagnosis of the ROOT CAUSE step,
        # which only mentions env issues when the root cause is truly env-related.
        _env_ctx = analysis.tracer_mistake_reason or ""
        _is_env_error = any(p in _env_ctx for p in _env_patterns)

        # Use tracerv2 mistake_reason as primary diagnosis if available
        tracer_reason = analysis.tracer_mistake_reason or ""
        diagnosis_text = (
            f"Root cause (frozen upstream diagnosis): {tracer_reason}\n"
            f"MI probe analysis: {analysis.mechanism_explanation[:200]}"
            if tracer_reason
            else f"Diagnosis: {analysis.mechanism_explanation[:300]}"
        )

        # _build_mi_feedback injection is intentionally disabled here.

        if _is_env_error:
            # Fix 5: specialized environment-fix prompt
            prompt = (
                f"You are helping a software engineering AI agent recover from an "
                f"environment/dependency error.\n\n"
                f"Task: {meta.task_description[:200]}\n"
                f"Error at step {error_step_index}: {error_step_action[:150]}\n"
                f"{diagnosis_text}\n"
                f"{skill_guide_text}\n"
                f"{prev_text}\n\n"
                f"The failure is caused by a missing dependency or environment issue, "
                f"NOT a logic bug. Provide a concrete fix:\n"
                f"1. Check the active interpreter, existing packages and test entry point offline\n"
                f"2. Where in the agent's workflow to run it (before which step)\n"
                f"3. If a workaround exists in the existing code, cite the file and function.\n\n"
                f"Format: 'Before step {error_step_index}, run [COMMAND] to check the existing environment without installing anything "
                f"because [Z]. Then retry the original action.'\n"
                f"Keep it under 3 sentences."
            )
        else:
            # Fix 3: 代码知识幻觉 — 要求 LLM 引用轨迹证据，禁止无据代码建议
            # Collect observable trajectory evidence for the target step
            obs_evidence = ""
            if target_step:
                obs_raw = (target_step.observation or "").strip()
                obs_evidence = (
                    f"Observed output at step {error_step_index} "
                    f"(first 300 chars): {obs_raw[:300]}"
                )
            # Pytest evidence: objective test failure output anchors the feedback
            test_evidence = ""
            if test_failure_output:
                _tf = test_failure_output.strip()[:500]
                test_evidence = f"\nPytest failure output (objective test evidence):\n```\n{_tf}\n```"
            prompt = (
                f"You are helping a software engineering AI agent fix a bug it failed to fix.\n\n"
                f"Task: {meta.task_description[:200]}\n"
                f"Error at step {error_step_index}: {error_step_action[:150]}\n"
                f"{obs_evidence}{test_evidence}\n"
                f"{diagnosis_text}\n"
                f"{ref_text}\n"
                f"{diff_text}\n"
                f"{skill_guide_text}\n"
                f"{prev_text}\n\n"
                f"Write a CONCRETE improvement instruction.\n"
                f"IMPORTANT: Only suggest specific file paths, function names, or code "
                f"changes if you can EITHER (a) cite evidence from the trajectory above, "
                f"OR (b) clearly derive the fix from the observed error message "
                f"(e.g., fixing a syntax error shown in the observation output). "
                f"Do NOT invent file names or function signatures that are not visible "
                f"in the trajectory or logically derivable from the observed error.\n"
                f"CRITICAL: 'ImportError: Failed to import test module' means a Python "
                f"syntax/import error inside the test code itself, NOT a missing package. "
                f"Do NOT suggest 'pip install' unless the observation explicitly shows "
                f"'ModuleNotFoundError: No module named X' or 'No module named X'.\n\n"
                f"Include:\n"
                f"1. Which file to edit (only if visible in the trajectory above)\n"
                f"2. What specific change to make, citing the step observation as evidence\n"
                f"3. Why this fixes the bug\n\n"
                f"Format: 'At step {error_step_index}, instead of [X], "
                f"[edit FILE at LINE/FUNCTION to change CODE_A to CODE_B, "
                f"as seen in step N: <observation snippet>] because [Z].'\n"
                f"Keep it under 3 sentences."
            )
        # generate_act_feedback needs direct output, not reasoning — disable thinking.
        # Qwen3: temperature=0.0 + thinking=ON causes degenerate out-loud thinking leakage.
        _no_thinking = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=3500,
            temperature=0.0,
            **_no_thinking,
        )
        raw = _message_text(response.choices[0].message)
        # Strip <think>...</think> blocks (Qwen3 thinking mode — closed tags)
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[-1].strip()
        # Strip unclosed <think> blocks (model started thinking but didn't close)
        if raw.startswith("<think>"):
            raw = re.sub(r"<think>[\s\S]*", "", raw).strip()

        # Fix 4: 指令泄漏过滤 — 检测并剥离系统 prompt 碎片和 thinking 内容外泄
        # 当 Qwen3 thinking 模式下 LLM 将内心独白写入正文而非 <think> 块时触发
        _leak_markers = (
            "Write a CONCRETE",
            "Here's a thinking process",
            "improvement instruction",
            "IMPORTANT: Only suggest",
            "You are helping a software",
            # Qwen3 thinking leakage: model narrates the prompt back
            "The user wants me to",
            "The user is asking me to",
            "I need to provide",
            "I need to write",
            "I should provide",
            "Let me analyze",
            "Let me think",
            "Okay, let me",
            "Sure, let me",
            "Here is my analysis",
            "Here's my analysis",
            "Here is the improvement",
            "Here's the improvement",
            "Based on the trajectory",
            "Based on the analysis",
            "Looking at the trajectory",
            "Looking at the task",
        )
        for marker in _leak_markers:
            if raw.startswith(marker):
                logger.warning("generate_act_feedback: detected prompt leakage (%r), stripping", marker[:30])
                raw = ""
                break
        # Also strip if the entire response is just a prompt fragment (no sentence ending)
        if raw and not any(c in raw for c in ".!?"):
            logger.warning("generate_act_feedback: response has no sentence ending, discarding")
            raw = ""

        # Fix 4b: 假 pip-install 幻觉过滤 — 非环境错误时，如果 LLM 仍以 pip install 开头，
        # 剥离该句并尝试保留后续有效内容（"If the issue persists..." / "Then ..."）
        if not _is_env_error and raw:
            _pip_prefixes = ("pip install", "Before step", "run `pip", "run pip")
            _raw_lower = raw.lower()
            if any(_raw_lower.startswith(p.lower()) for p in _pip_prefixes):
                logger.warning(
                    "generate_act_feedback: detected spurious pip-install suggestion "
                    "(Fix 5 not triggered), stripping"
                )
                # Try to salvage text after "If the issue persists" / "Then retry"
                for salvage_marker in ("If the issue persists", "Then retry", "Additionally"):
                    idx = raw.find(salvage_marker)
                    if idx > 0:
                        raw = raw[idx:]
                        break
                else:
                    raw = ""  # nothing to salvage

        if not raw:
            # Fallback: plain directional feedback without code specifics
            raw = (
                f"At step {error_step_index}, the agent made an error "
                f"({analysis.predicted_error_type or 'unclassified'}). "
                f"Review the action taken and its observation carefully before retrying."
            )

        # Collapse newlines, cap at 900 chars ending at a sentence boundary
        raw = raw.replace("\n", " ").strip()
        if len(raw) > 900:
            cutoff = raw[:900].rfind(". ")
            if cutoff > 200:
                raw = raw[:cutoff + 1]
            else:
                raw = raw[:900]
        return raw

    def reflect_on_failure(
        self,
        task_description: str,
        ca_feedback: str,
        new_trajectory_path: str,
    ) -> dict:
        """Diagnose why re-execution failed despite CA feedback.

        Returns dict with keys:
            failure_reason: "capability" | "analysis" | "feedback"
            explanation: str
            revised_guidance: str | None

        Uses last 10 steps for context. Default fallback and non-standard values
        normalize to "capability" (task ceiling), not "feedback" (loop continuer).
        """
        try:
            _, new_steps = TrajectoryRecorder.load(new_trajectory_path)
            # Use last 10 steps for richer context (was 5)
            last_steps = new_steps[-10:] if new_steps else []
            n_total = len(new_steps)
            traj_summary = "\n".join(
                f"  Step {s.step_index}/{n_total} [{s.action_type}]: "
                f"{s.action_content[:120]} → {s.observation[:120]}"
                for s in last_steps
            ) or "(no steps)"
        except Exception:
            traj_summary = "(could not load new trajectory)"
            n_total = 0

        prompt = (
            f"A software engineering AI agent failed at a task even after receiving "
            f"improvement feedback. Diagnose WHY the re-execution still failed.\n\n"
            f"Original task: {task_description[:300]}\n"
            f"CA feedback given: {ca_feedback[:400]}\n"
            f"New trajectory after feedback (last steps, {n_total} total):\n{traj_summary}\n\n"
            f"Diagnose the failure reason. Choose exactly one:\n"
            f'- "capability": The agent attempted the feedback\'s approach but the task\n'
            f'  requires knowledge or reasoning the model fundamentally lacks. Signs:\n'
            f'  agent followed feedback direction, tried multiple approaches, but still\n'
            f'  could not produce a correct patch. Also use when the trajectory shows the\n'
            f'  agent ran many steps without making progress on the core problem.\n'
            f'- "analysis": CA diagnosis pointed to wrong step/file/cause. Signs: agent\n'
            f'  followed feedback exactly but the real issue was in a different location.\n'
            f'- "feedback": Analysis was correct but feedback lacked actionable detail.\n'
            f'  Signs: agent ignored key instructions, or feedback was missing file path,\n'
            f'  exact code change, or precise line number needed to execute correctly.\n\n'
            f"Respond with JSON only:\n"
            f'{{"failure_reason": "<capability|analysis|feedback>", '
            f'"evidence": "<1-2 sentences citing specific steps from trajectory above>", '
            f'"explanation": "<1-2 sentences>", '
            f'"revised_guidance": "<concrete new instruction if feedback/analysis, else null>"}}'
        )
        # reflect_on_failure needs deterministic JSON output — disable thinking.
        # Qwen3: temperature=0.0 + thinking=ON causes degenerate out-loud thinking leakage.
        _no_thinking = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        response = self._client.chat.completions.create(
            model=self.config["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.0,
            **_no_thinking,
        )
        raw = _message_text(response.choices[0].message) or "{}"
        # Strip thinking blocks (same pattern as generate_act_feedback)
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[-1].strip()
        if raw.startswith("<think>"):
            raw = re.sub(r"<think>[\s\S]*", "", raw).strip()
        # Strip thinking leakage in reflect_on_failure output
        _reflect_leak_markers = (
            "The user wants me to",
            "The user is asking",
            "I need to diagnose",
            "I need to analyze",
            "Let me analyze",
            "Let me think",
            "Okay, let me",
            "Here's my analysis",
            "Here is my analysis",
            "Looking at the trajectory",
        )
        for marker in _reflect_leak_markers:
            if raw.startswith(marker):
                # Try to find the JSON block after the thinking text
                m = re.search(r"\{[\s\S]*\}", raw)
                if m:
                    raw = m.group()
                else:
                    raw = "{}"
                break
        result = _extract_json(raw) or {"failure_reason": "capability", "explanation": raw[:200], "revised_guidance": None}
        # Normalize: only accept valid reasons; default non-standard to "capability"
        if result.get("failure_reason") not in ("capability", "analysis", "feedback"):
            result["failure_reason"] = "capability"
        return result

    def _preliminary_locate(self, meta, steps) -> str:
        """Deprecated: replaced by TracerV2Locator.locate() in analyze_trajectory_testing."""
        # Kept for backward-compat with training-mode callers that pass ground-truth step_id directly.
        for step in reversed(steps):
            if "error" in step.observation.lower() or "failed" in step.observation.lower():
                return step.step_id
        return steps[-1].step_id if steps else ""

    def _get_step_context(self, steps, step_id: str) -> str:
        target = next((s for s in steps if s.step_id == step_id), None)
        if target is None:
            return ""
        ctx_steps = [s for s in steps
                     if abs(s.step_index - target.step_index) <= 2]
        return "\n".join(
            f"Step {s.step_index} [{s.action_type}]: {s.action_content[:100]} "
            f"→ {s.observation[:100]}"
            for s in ctx_steps
        )

    def _format_contrastive(self, similar, target_step_id: str,
                             probe_results: dict) -> str:
        if not similar:
            return "No similar successful trajectories found for comparison."
        lines = [f"Found {len(similar)} similar successful trajectories:"]
        for entry in similar:
            lines.append(f"- {entry.task_id}: {len(entry.key_steps)} steps")
        return "\n".join(lines)

    def run_two_stage(
        self,
        trajectory_path: str,
        phase1_only: bool = False,
        locator: Any = None,
    ) -> dict[str, Any]:
        """
        两阶段分析：定位 + MI 精细分析解耦接口。

        Phase 1 - 定位（轻量）：
            使用 TracerV2 或 keyword heuristic 定位错误步骤，返回
            (predicted_step_id, predicted_error_type, mistake_reason) 及耗时。

        Phase 2 - MI 精细分析（重）：
            基于 Phase 1 的 error_type，调用 MI Doc Library 选出探针序列，
            生成结构化 MI 分析指南和 Act Agent 反馈文本。

        Args:
            trajectory_path: 轨迹文件路径。
            phase1_only: 仅运行阶段1（定位），跳过 MI 精细分析，用于对比实验。

        Returns:
            {
              "phase1": {
                "predicted_step_id": str,
                "predicted_error_type": str | None,
                "mistake_reason": str,
                "elapsed_s": float,
                "method": "tracerv2" | "keyword_heuristic",
              },
              "phase2": None | {
                "mi_methods_selected": list[str],   # doc_id 列表
                "mi_analysis_guide": str,
                "feedback": str,
                "elapsed_s": float,
              },
              "total_elapsed_s": float,
            }
        """
        total_start = time.monotonic()

        # ── Phase 1: 定位 ──────────────────────────────────────────────────────
        phase1_start = time.monotonic()
        meta, steps = TrajectoryRecorder.load(trajectory_path)

        if locator is not None:
            # External locator (e.g. DirectLLMLocator v2)
            direct_attr = locator.locate(meta, steps)
            # Map DirectAttribution fields → TracerAttribution
            _direct_step = next(
                (s for s in steps if s.step_id == direct_attr.error_step_id), None
            )
            attribution = TracerAttribution(
                mistake_step_id=direct_attr.error_step_id,
                mistake_step_index=direct_attr.error_step_index,
                mistake_agent="act_agent",
                mistake_reason=direct_attr.reason,
            )
            phase1_method = "direct_llm_v2"
            logger.info(
                "run_two_stage Phase1 [direct_llm_v2]: task=%s step=%s reason=%s",
                meta.task_id,
                attribution.mistake_step_id,
                attribution.mistake_reason[:100],
            )
        elif self._use_tracerv2:
            attribution: TracerAttribution = self._tracer.locate(meta, steps)
            phase1_method = "tracerv2"
            logger.info(
                "run_two_stage Phase1 [tracerv2]: task=%s step=%s reason=%s",
                meta.task_id,
                attribution.mistake_step_id,
                attribution.mistake_reason[:100],
            )
        else:
            heuristic_step_id = self._preliminary_locate(meta, steps)
            heuristic_step = next(
                (s for s in steps if s.step_id == heuristic_step_id), None
            )
            attribution = TracerAttribution(
                mistake_step_id=heuristic_step_id,
                mistake_step_index=heuristic_step.step_index if heuristic_step else 0,
                mistake_agent="act_agent",
                mistake_reason="[keyword heuristic] error keyword found in observation",
            )
            phase1_method = "keyword_heuristic"
            logger.info(
                "run_two_stage Phase1 [keyword_heuristic]: task=%s step=%s",
                meta.task_id,
                attribution.mistake_step_id,
            )

        inferred_error_type = self._infer_error_type_from_reason(
            attribution.mistake_reason
        )
        phase1_elapsed = time.monotonic() - phase1_start

        phase1_result: dict[str, Any] = {
            "predicted_step_id": attribution.mistake_step_id,
            "predicted_error_type": inferred_error_type,
            "mistake_reason": attribution.mistake_reason,
            "elapsed_s": round(phase1_elapsed, 3),
            "method": phase1_method,
        }

        if phase1_only:
            return {
                "phase1": phase1_result,
                "phase2": None,
                "total_elapsed_s": round(time.monotonic() - total_start, 3),
            }

        # ── Phase 2: MI 精细分析 ───────────────────────────────────────────────
        phase2_start = time.monotonic()

        # 从 MI Doc Library 选出最匹配的方法卡片（按 compute_cost 从低到高）
        selected_docs = self._mi_lib.select(
            inferred_error_type, max_cost=2, max_results=3
        )
        mi_methods_selected = [card.doc_id for card in selected_docs]

        # 获取结构化分析指南（使用第一张成本最低的卡片）
        mi_analysis_guide = self._get_mi_analysis_guide(inferred_error_type)

        # 执行探针序列获取 MI 信号
        registered = {d["function"]["name"] for d in self.probes.get_tool_definitions()}
        probe_names = self._select_probes_by_error_type(inferred_error_type, registered)
        probe_results = self._execute_probes(
            trajectory_path, attribution.mistake_step_id, probe_names
        )

        # 构造 AnalysisResult，走 generate_act_feedback 获得含 Fix 1-5 修复的反馈
        analysis = AnalysisResult(
            trajectory_id=meta.trajectory_id,
            error_step_id=attribution.mistake_step_id,
            predicted_step_id=attribution.mistake_step_id,
            predicted_error_type=inferred_error_type,
            mechanism_explanation=attribution.mistake_reason,
            quantitative_evidence=[],
            confidence=0.7,
            skill_used=None,
            skill_decision=None,
            tracer_mistake_reason=attribution.mistake_reason,
        )
        feedback = self.generate_act_feedback(trajectory_path, analysis)

        phase2_elapsed = time.monotonic() - phase2_start

        phase2_result: dict[str, Any] = {
            "mi_methods_selected": mi_methods_selected,
            "mi_analysis_guide": mi_analysis_guide,
            "feedback": feedback,
            "elapsed_s": round(phase2_elapsed, 3),
        }

        logger.info(
            "run_two_stage Phase2: task=%s error_type=%s docs=%s probes=%s",
            meta.task_id,
            inferred_error_type,
            mi_methods_selected,
            probe_names,
        )

        return {
            "phase1": phase1_result,
            "phase2": phase2_result,
            "total_elapsed_s": round(time.monotonic() - total_start, 3),
        }
