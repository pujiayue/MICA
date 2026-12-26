"""Act Agent built on OpenHands Software Agent SDK (V1)."""

import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from mirca.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryStep
from mirca.utils.logging import PhaseLogger, get_logger
from mirca.utils.prompt_loader import load_prompt
from mirca.utils.telemetry import StatusCode, tracer

logger = get_logger("mirca.act_agent")

SWE_OFFLINE_SYSTEM_POLICY = """<SWE_BENCH_OFFLINE_POLICY>
This SWE-bench case is hermetic. The repository, pinned base commit, runtime,
dependencies, and tests are already present locally.

MANDATORY RULES:
- Never access the public Internet or any external service.
- Never run git clone, git fetch, git pull, git ls-remote, or a networked submodule operation.
- Never run curl, wget, a browser, or an HTTP client against a non-localhost address.
- Never install, update, or download packages with pip, uv, conda, apt, npm, yarn, cargo, or similar tools.
- Never contact Docker Hub, GHCR, PyPI, GitHub, Hugging Face, npm, Conda, or another registry.
- Use only the existing repository, preinstalled runtime, local caches, and localhost services.
- If a dependency is missing, report the local environment gap; do not try to install it.
- Prefer focused tests over an entire repository test suite.
</SWE_BENCH_OFFLINE_POLICY>"""


def apply_swe_offline_policy(system_prompt: str, benchmark: str) -> str:
    """Add the per-case offline contract to SWE prompts only (GAIA may use web)."""
    if not str(benchmark).strip().lower().startswith("swe"):
        return system_prompt
    if "<SWE_BENCH_OFFLINE_POLICY>" in system_prompt:
        return system_prompt
    return f"{system_prompt.rstrip()}\n\n{SWE_OFFLINE_SYSTEM_POLICY}"

_ERROR_KEYWORDS = (
    "Traceback", "Error:", "error:", "FAILED", "FAIL", "assert", "AssertionError",
    "SyntaxError", "TypeError", "ValueError", "AttributeError", "ImportError",
    "ModuleNotFoundError", "FileNotFoundError", "PermissionError", "KeyError",
    "IndexError", "NameError", "RuntimeError", "Exception", "fatal:", "FAILED",
    "test session starts", "short test summary", "====", "----",
)


def _truncate_observation(text: str, max_chars: int, smart: bool = True) -> str:
    """Truncate observation text, preserving error-relevant lines when smart=True.

    Smart mode: allocate half the budget to the tail (most recent output),
    and use the other half to extract error-related lines from the head.
    Plain mode: simple prefix truncation (legacy behaviour).
    """
    if not smart or len(text) <= max_chars:
        return text[:max_chars]

    tail_budget = max_chars // 2
    head_budget = max_chars - tail_budget

    tail = text[-tail_budget:]

    # Extract error-relevant lines from the full text (not the tail)
    error_lines: list[str] = []
    used = 0
    for line in text.splitlines():
        if any(kw in line for kw in _ERROR_KEYWORDS):
            chunk = line[:120] + "\n"
            if used + len(chunk) > head_budget:
                break
            error_lines.append(chunk)
            used += len(chunk)

    if error_lines:
        head = "".join(error_lines)
        return head + "\n[...]\n" + tail
    # Fallback: plain head
    return text[:head_budget] + "\n[...]\n" + tail


@dataclass
class TaskResult:
    task_id: str
    trajectory_id: str
    trajectory_path: str
    success: bool
    total_steps: int
    final_patch: str = ""
    error: str | None = None
    skills_retrieved: list = None  # list of {name, score, description} dicts
    system_prompt_snapshot: str = ""  # first 500 chars of final system prompt

    def __post_init__(self):
        if self.skills_retrieved is None:
            self.skills_retrieved = []


class ActAgent:
    """
    Act Agent (执行侧) built on OpenHands Software Agent SDK V1.

    Usage:
        agent = ActAgent(config)
        result = agent.run(task_id, task_description, workspace="/path/to/repo")

    Trajectory recording:
    - Each ActionEvent → one TrajectoryStep (written immediately)
    - Each ObservationEvent → record_observation() patches the step on disk
    - After run(): git diff HEAD captured as final_patch in TrajectoryMeta

    Skills injection:
    - If config["skills_evolution"]["library_path"] exists, a SkillRetriever is
      loaded once at init time and used to prepend relevant skills to the system
      prompt before each task.  Set skills_evolution.enabled=false to disable.
    """

    def __init__(self, config: dict[str, Any], trajectory_dir: str = "data/trajectories"):
        self.config = config
        self.trajectory_dir = Path(trajectory_dir)
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir = config.get("log_dir", "logs/phase1_act_agent")
        self._skill_retriever = self._init_skill_retriever(config)
        self._mi_doclib = self._init_mi_doclib(config)

    # ------------------------------------------------------------------
    # MI Doc Library initialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _init_mi_doclib(config: dict[str, Any]) -> Optional[Any]:
        """Load MIDocLibrary if use_mi_doclib is enabled in config."""
        se_cfg = config.get("skills_evolution", {})
        if not se_cfg.get("use_mi_doclib", False):
            return None
        try:
            from mirca.mi_doc_library import MIDocLibrary
            lib = MIDocLibrary()
            logger.info("MIDocLibrary: loaded %d cards", len(lib._cards))
            return lib
        except Exception as exc:
            logger.warning("MIDocLibrary: init failed (%s) — disabled", exc)
            return None

    def _build_mi_doclib_hint(self, task_description: str) -> str:
        """Select MI Doc card for the task and return a brief trigger hint."""
        if self._mi_doclib is None:
            return ""
        se_cfg = self.config.get("skills_evolution", {})
        max_chars = int(se_cfg.get("mi_doclib_max_chars", 400))
        max_cost = int(se_cfg.get("mi_doclib_max_cost", 1))

        error_type = self._mi_doclib.infer_error_type(task_description)
        cards = self._mi_doclib.select(error_type, max_cost=max_cost, max_results=1)
        if not cards:
            return ""

        card = cards[0]
        hint_parts = []
        if card.trigger_conditions:
            # Extract first few lines of trigger_conditions
            lines = [l for l in card.trigger_conditions.strip().splitlines() if l.strip()]
            hint_parts.append(f"[MI Doc: {card.method_name}]\n" + "\n".join(lines[:4]))

        hint = "\n".join(hint_parts)
        if len(hint) > max_chars:
            hint = hint[:max_chars] + "…"

        logger.debug("MIDocLibrary: error_type=%s → card=%s hint_len=%d",
                     error_type, card.doc_id, len(hint))
        return hint

    # ------------------------------------------------------------------
    # Skills retriever initialisation (called once at construction time)
    # ------------------------------------------------------------------

    @staticmethod
    def _init_skill_retriever(config: dict[str, Any]) -> Optional[Any]:
        """
        Load a SkillRetriever from the configured library JSON if available.

        Returns None (and logs a warning) when:
        - skills_evolution.enabled is False
        - library_path does not exist yet (pipeline not yet run)
        - mirca.skills import fails for any reason
        """
        se_cfg = config.get("skills_evolution", {})
        if not se_cfg.get("enabled", True):
            logger.info("SkillRetriever: disabled via config")
            return None

        lib_path = se_cfg.get("library_path", "data/skills/library.json")
        if not Path(lib_path).exists():
            logger.info(
                "SkillRetriever: library not found at %s — skill injection disabled "
                "(run SkillEvolutionPipeline to build it)", lib_path
            )
            return None

        try:
            from mirca.skills import SkillLibrary, SkillRetriever, make_embedding_service

            embed_model = se_cfg.get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
            )
            library = SkillLibrary.load(lib_path)
            threshold = float(se_cfg.get("similarity_threshold", 0.30))
            dyn_high = float(se_cfg.get("dynamic_threshold_high", 0.30))
            dyn_low = float(se_cfg.get("dynamic_threshold_low", 0.15))
            embed = make_embedding_service(mock=False, model_name=embed_model)
            retriever = SkillRetriever(
                embed,
                similarity_threshold=threshold,
                dynamic_threshold_high=dyn_high,
                dynamic_threshold_low=dyn_low,
            )
            retriever.load_library(library)
            logger.info(
                "SkillRetriever: loaded %d skills from %s (threshold=%.2f, dyn=%.2f/%.2f)",
                len(library), lib_path, threshold, dyn_high, dyn_low,
            )
            return retriever
        except Exception as exc:
            logger.warning("SkillRetriever: init failed (%s) — skill injection disabled", exc)
            return None

    # ------------------------------------------------------------------
    # Skills retrieval helper
    # ------------------------------------------------------------------

    def _retrieve_skills(self, task_id: str, task_description: str) -> list:
        """Return retrieved skills for this task.

        Prepends task_id to the query so repo-aware scoring can detect the
        source repository (e.g. "owner__package-number" → repo="package").

        When skills_evolution.use_dynamic_threshold=True, returns a list of
        ScoredSkill objects (with .skill, .score, .tier). Otherwise returns
        plain CodingSkill objects.  Both types are accepted by SkillInjector.

        When skills_evolution.gene_random=True, returns randomly selected genes
        instead of semantically retrieved ones (E15a control experiment).
        """
        if self._skill_retriever is None:
            return []
        se_cfg = self.config.get("skills_evolution", {})
        top_k = int(se_cfg.get("top_k", 3))
        use_dynamic = se_cfg.get("use_dynamic_threshold", False)

        # E15a control: random gene selection bypasses retrieval quality
        if se_cfg.get("gene_random", False):
            try:
                import random
                all_skills = list(getattr(self._skill_retriever, "_skills", []))
                if not all_skills:
                    return []
                k = min(top_k, len(all_skills))
                return random.sample(all_skills, k)
            except Exception as exc:
                logger.warning("SkillRetriever: random selection failed (%s)", exc)
                return []

        # Prepend task_id so infer_repo_from_query() can extract the repo name
        query = f"{task_id}\n{task_description}"[:800]
        try:
            if use_dynamic:
                return self._skill_retriever.retrieve_dynamic(query, top_k=top_k)
            return self._skill_retriever.retrieve(query, top_k=top_k)
        except Exception as exc:
            logger.warning("SkillRetriever: retrieval failed (%s)", exc)
            return []

    def run(
        self,
        task_id: str,
        task_description: str,
        benchmark: str = "swebench_lite",
        workspace: str | None = None,
        split: str = "train",
        ca_feedback: str | None = None,
        task_fail_to_pass: list[str] | None = None,
        task_test_patch: str | None = None,
        task_pass_to_pass: list[str] | None = None,
    ) -> TaskResult:
        """Run a single task and record the full trajectory.

        Args:
            ca_feedback: Optional targeted improvement instruction from the Critical
                         Agent. If provided, prepended to the system prompt before
                         the task-specific skills section.
            task_fail_to_pass: FAIL_TO_PASS test IDs from SWE-bench metadata.
                         When provided, success is determined by actually running
                         these tests (returncode==0), not by agent self-declaration.
            task_test_patch: The test_patch from SWE-bench metadata (injects
                         FAIL_TO_PASS test functions that don't exist in the base
                         repo). Must be applied before running FAIL_TO_PASS tests.
            task_pass_to_pass: PASS_TO_PASS test IDs from SWE-bench metadata.
                         Tests that must STILL PASS after the patch (regression check).
                         Official SWE-bench requires both FTP and PTP to count as resolved.
        """
        trajectory_id = str(uuid.uuid4())
        split_dir = self.trajectory_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = split_dir / f"{task_id}_{trajectory_id[:8]}.jsonl"

        recorder = TrajectoryRecorder(trajectory_path)
        recorder.start(
            trajectory_id=trajectory_id,
            task_id=task_id,
            task_description=task_description,
            benchmark=benchmark,
            model=self.config.get("model", ""),
        )

        # Build system prompt with skills injected, optionally prepend CA feedback
        skills = self._retrieve_skills(task_id, task_description)
        system_prompt = self._build_system_prompt(task_description, skills)
        if ca_feedback:
            system_prompt = (
                f"[Critical Agent Feedback for this task]\n{ca_feedback}\n\n"
                + system_prompt
            )
        # Prepend MI Doc Library hint (failure type guidance) when enabled
        mi_hint = self._build_mi_doclib_hint(task_description)
        if mi_hint:
            system_prompt = mi_hint + "\n\n" + system_prompt
        system_prompt = apply_swe_offline_policy(system_prompt, benchmark)

        # Serialise skills metadata for downstream logging
        # Handles both plain CodingSkill and ScoredSkill (dynamic retrieval)
        def _skill_meta(item) -> dict:
            if hasattr(item, "skill"):  # ScoredSkill
                s = item.skill
                return {
                    "name": s.name,
                    "document": s.document[:200],
                    "actions": s.actions,
                    "score": round(item.score, 4),
                    "tier": item.tier,
                }
            return {  # plain CodingSkill
                "name": item.name,
                "document": item.document[:200],
                "actions": item.actions,
            }

        skills_meta = [_skill_meta(s) for s in skills]

        t0 = time.time()
        with tracer().start_as_current_span("act_agent.run") as span:
            span.set_attribute("mirca.task_id", task_id)
            span.set_attribute("mirca.benchmark", benchmark)
            span.set_attribute("mirca.split", split)
            span.set_attribute("gen_ai.request.model", self.config.get("model", ""))
            span.set_attribute("mirca.skills_injected", len(skills))

            with PhaseLogger("act_agent", self._log_dir, trajectory_id) as phase_log:
                phase_log.log("task_start", {
                    "task_id": task_id, "benchmark": benchmark,
                    "split": split, "skills_injected": len(skills),
                    "skills_names": [s["name"] for s in skills_meta],
                })
                try:
                    _web_search_benchmarks = {"simpledeepsearcher", "tau_bench", "intercode"}
                    success, steps, final_patch, error = self._run_openhands(
                        task_description, workspace, recorder, trajectory_id,
                        system_prompt=system_prompt,
                        fail_to_pass=task_fail_to_pass,
                        test_patch=task_test_patch,
                        pass_to_pass=task_pass_to_pass,
                        enable_web_search=benchmark in _web_search_benchmarks,
                    )
                    recorder.finish(success, final_patch=final_patch)
                    elapsed_ms = int((time.time() - t0) * 1000)
                    span.set_attribute("mirca.success", success)
                    span.set_attribute("mirca.steps", len(steps))
                    span.set_attribute("mirca.patch_bytes", len(final_patch))
                    span.set_attribute("mirca.duration_ms", elapsed_ms)
                    phase_log.log("task_end", {
                        "task_id": task_id, "success": success,
                        "steps": len(steps), "patch_bytes": len(final_patch),
                        "duration_ms": elapsed_ms,
                        "skills_injected": len(skills),
                        "skills_names": [s["name"] for s in skills_meta],
                    })
                    return TaskResult(
                        task_id=task_id,
                        trajectory_id=trajectory_id,
                        trajectory_path=str(trajectory_path),
                        success=success,
                        total_steps=len(steps),
                        final_patch=final_patch,
                        error=error,
                        skills_retrieved=skills_meta,
                        system_prompt_snapshot=system_prompt[:500],
                    )
                except Exception as e:
                    elapsed_ms = int((time.time() - t0) * 1000)
                    final_patch = self._capture_final_patch(workspace or str(Path.cwd()))
                    recorder.finish(success=False, final_patch=final_patch)
                    span.record_exception(e)
                    span.set_status(StatusCode.ERROR, str(e))
                    span.set_attribute("mirca.success", False)
                    span.set_attribute("mirca.duration_ms", elapsed_ms)
                    logger.exception("Task %s failed with exception", task_id)
                    return TaskResult(
                        task_id=task_id,
                        trajectory_id=trajectory_id,
                        trajectory_path=str(trajectory_path),
                        success=False,
                        total_steps=0,
                        final_patch=final_patch,
                        error=str(e),
                        skills_retrieved=skills_meta,
                        system_prompt_snapshot=system_prompt[:500],
                    )

    def _build_system_prompt(self, task_description: str, skills: list) -> str:
        """
        Build the system prompt, prepending retrieved skills if any.
        Falls back gracefully if skills injection fails.
        """
        base = load_prompt("§ACT-MAIN-01", task_description=task_description)
        if not skills:
            return base
        try:
            from mirca.skills import SkillInjector
            se_cfg = self.config.get("skills_evolution", {})
            max_chars = int(se_cfg.get("max_inject_chars", 3000))
            avoid_only = bool(se_cfg.get("gene_avoid_only", False))
            injector = SkillInjector(max_chars=max_chars)
            return injector.inject(base, skills, position="prepend", avoid_only=avoid_only)
        except Exception as exc:
            logger.warning("SkillInjector: injection failed (%s) — using base prompt", exc)
            return base

    def _run_openhands(
        self,
        task_description: str,
        workspace: str | None,
        recorder: TrajectoryRecorder,
        trajectory_id: str,
        system_prompt: str = "",
        fail_to_pass: list[str] | None = None,
        test_patch: str | None = None,
        pass_to_pass: list[str] | None = None,
        enable_web_search: bool = False,
    ) -> tuple[bool, list[TrajectoryStep], str, str | None]:
        """
        Core execution using OpenHands Software Agent SDK V1.

        Returns (success, steps, final_patch, error_message).

        SDK callback contract:
        - Callbacks are passed as `callbacks=[fn]` to Conversation(), NOT via on_event().
        - ActionEvent  → agent action (thought + tool call)
        - ObservationEvent → tool result, matched to ActionEvent by action_id
        """
        from openhands.sdk import LLM, Agent, Conversation, Tool
        from openhands.sdk.event.llm_convertible import ActionEvent, ObservationEvent
        from openhands.tools.file_editor import FileEditorTool
        from openhands.tools.terminal import TerminalTool
        from openhands.tools.task_tracker import TaskTrackerTool
        if enable_web_search:
            from mirca.act_agent.web_search_tool import WebSearchTool  # registers "web_search"  # noqa: F401

        llm_kwargs = dict(
            model=self.config["model"],
            api_key=self.config.get("api_key", "local-placeholder"),
            base_url=self.config.get("base_url"),
            max_tokens=self.config.get("max_tokens", 32768),
            temperature=self.config.get("temperature", 0.6),
        )
        if self.config.get("top_p") is not None:
            llm_kwargs["top_p"] = float(self.config["top_p"])
        if self.config.get("top_k") is not None:
            llm_kwargs["top_k"] = int(self.config["top_k"])
        llm = LLM(**llm_kwargs)

        if not system_prompt:
            system_prompt = load_prompt("§ACT-MAIN-01", task_description=task_description)

        # LLMSummarizingCondenser: automatically summarizes old conversation history
        # when event count exceeds condenser_max_size, preventing ContextWindowExceeded.
        # Ref: OpenHands SDK examples/01_standalone_sdk/14_context_condenser.py
        condenser = None
        if self.config.get("condenser_enabled", True):
            try:
                from openhands.sdk.context.condenser import LLMSummarizingCondenser
                condenser_llm = llm.model_copy(update={"usage_id": "condenser"})
                condenser = LLMSummarizingCondenser(
                    llm=condenser_llm,
                    max_size=int(self.config.get("condenser_max_size", 30)),
                    keep_first=int(self.config.get("condenser_keep_first", 2)),
                )
                logger.debug("LLMSummarizingCondenser enabled (max_size=%d)", condenser.max_size)
            except Exception as exc:
                logger.warning("LLMSummarizingCondenser unavailable (%s); proceeding without condenser", exc)

        tool_list = [
            Tool(name=TerminalTool.name),
            Tool(name=FileEditorTool.name),
            Tool(name=TaskTrackerTool.name),
        ]
        if enable_web_search:
            tool_list.append(Tool(name="web_search"))

        agent = Agent(
            llm=llm,
            system_message=system_prompt,
            tools=tool_list,
            **({"condenser": condenser} if condenser is not None else {}),
        )

        cwd = workspace or str(Path.cwd())

        steps: list[TrajectoryStep] = []
        step_index = [0]
        # tool_call_id → TrajectoryStep, for pairing with ObservationEvent
        pending: dict[str, TrajectoryStep] = {}

        def on_event(event):
            if isinstance(event, ActionEvent):
                step_index[0] += 1
                thought_text = " ".join(t.text for t in (event.thought or []))
                # Use action summary if available, else fall back to thought/action str
                action_content = getattr(event, "summary", None) or thought_text[:300] or str(event.action)
                raw_llm = event.reasoning_content or thought_text

                step = TrajectoryStep.create(
                    step_index=step_index[0],
                    action_type=event.tool_name or "unknown",
                    action_content=action_content,
                    observation="",   # filled when ObservationEvent arrives
                    raw_llm_output=raw_llm,
                    metadata={
                        "event_source": str(event.source),
                        "tool_call_id": str(event.tool_call_id),
                        "event_id": str(event.id),
                    },
                )
                steps.append(step)
                recorder.record_step(step)
                # Index by tool_call_id (stable across action/observation pairing)
                pending[str(event.tool_call_id)] = step

            elif isinstance(event, ObservationEvent):
                # Match by tool_call_id (reliable) instead of action event id
                matched = pending.pop(str(event.tool_call_id), None)
                if matched is not None:
                    # Keep observations short to avoid context overflow (32k limit)
                    obs_max = int(self.config.get("obs_max_chars", 600))
                    smart_trunc = bool(self.config.get("obs_smart_truncate", True))
                    obs_text = _truncate_observation(event.observation.text, obs_max, smart_trunc)
                    matched.observation = obs_text
                    # Persist the observation update to JSONL
                    recorder.record_observation(matched.step_id, obs_text)

        max_iter = int(self.config.get("act_max_iterations", self.config.get("max_iteration_per_run", 14)))
        conversation = Conversation(agent=agent, workspace=cwd, callbacks=[on_event],
                                    max_iteration_per_run=max_iter)
        conversation.send_message(task_description)
        try:
            conversation.run()
        except Exception as conv_exc:
            exc_str = str(conv_exc)
            # ContextWindowExceeded mid-run: treat completed steps as partial success
            if "ContextWindowExceeded" in exc_str or "context_length_exceeded" in exc_str.lower():
                logger.warning(
                    "Context window exceeded after %d steps — returning partial trajectory",
                    len(steps),
                )
                final_patch = self._capture_final_patch(cwd)
                return False, steps, final_patch, f"context_overflow: {exc_str[:200]}"
            raise

        final_patch = self._capture_final_patch(cwd)

        # Prefer test-based evaluation when FAIL_TO_PASS test list is provided.
        # Fall back to FINISHED self-declaration for non-SWE-bench tasks.
        if fail_to_pass and cwd:
            ftp_pass = self._check_success_via_tests(cwd, fail_to_pass, test_patch=test_patch)
            ptp_pass = True
            if ftp_pass and pass_to_pass:
                ptp_pass = self._check_pass_to_pass_tests(cwd, pass_to_pass)
            success = ftp_pass and ptp_pass
            finished_status = self._check_success_via_finished(conversation)
            logger.debug(
                "Success check: ftp_pass=%s  ptp_pass=%s  finished_declared=%s  patch_bytes=%d",
                ftp_pass, ptp_pass, finished_status, len(final_patch),
            )
        else:
            success = self._check_success_via_finished(conversation)

        return success, steps, final_patch, None

    @staticmethod
    def _classify_test_ids(
        fail_to_pass: list[str],
    ) -> tuple[list[str], list[str]]:
        """Split test IDs into pytest format and unittest format.

        Pytest format:  "path/to/test.py::Class::method"  (contains '::')
        Unittest format: "test_method (module.Class)"     (contains '(')
        """
        pytest_ids, unittest_ids = [], []
        for tid in fail_to_pass:
            if "::" in tid:
                pytest_ids.append(tid)
            else:
                # Convert "test_method (a.b.ClassName)" → "a.b.ClassName.test_method"
                import re
                m = re.match(r"(\w+)\s+\(([^)]+)\)", tid)
                if m:
                    unittest_ids.append(f"{m.group(2)}.{m.group(1)}")
                else:
                    pytest_ids.append(tid)  # unknown format, try pytest
        return pytest_ids, unittest_ids

    # Preferred legacy interpreter for SWE-bench host smoke evaluation.
    _SWEBENCH_PYTHON = os.environ.get("MIRCA_SWEBENCH_PYTHON", "")

    @classmethod
    def _swebench_python(cls) -> str:
        """Select a Python that still provides stdlib modules used by old repos.

        Python 3.13 removed `imghdr`, which makes historical Sphinx releases
        fail during collection before their target test can run. The official
        benchmark venv currently uses Python 3.12 and is a safe host-smoke
        fallback when the legacy 3.9 environment is unavailable.
        """
        candidates = [
            os.environ.get("MIRCA_SWEBENCH_PYTHON", ""),
            cls._SWEBENCH_PYTHON,
            str(
                Path(__file__).resolve().parents[3]
                / "official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
            ),
            sys.executable,
        ]
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return candidate
        return sys.executable

    def _apply_test_patch(self, workspace: str, test_patch: str) -> list[str]:
        """Apply SWEBench test_patch to inject FAIL_TO_PASS test functions.

        Returns list of modified files (for later restoration).
        SWEBench FAIL_TO_PASS tests don't exist in the base repo — they're
        injected via test_patch before evaluation.
        """
        if not test_patch or not test_patch.strip():
            return []
        import tempfile
        modified = [
            line[6:] for line in test_patch.splitlines()
            if line.startswith("+++ b/")
        ]
        pf = tempfile.NamedTemporaryFile(mode="w", suffix=".diff", delete=False)
        try:
            pf.write(test_patch)
            pf.flush()
            pf.close()
            r = subprocess.run(
                ["git", "apply", "--whitespace=fix", pf.name],
                cwd=workspace, capture_output=True, text=True, timeout=30,
            )
            if r.returncode != 0:
                # Try 3-way merge
                r2 = subprocess.run(
                    ["git", "apply", "--3way", "--whitespace=fix", pf.name],
                    cwd=workspace, capture_output=True, text=True, timeout=30,
                )
                if r2.returncode != 0:
                    # Check if already applied
                    for rel in modified:
                        fp = Path(workspace) / rel
                        if fp.exists():
                            content = fp.read_text(errors="replace")
                            new_lines = [
                                line[1:] for line in test_patch.splitlines()
                                if line.startswith("+") and not line.startswith("+++")
                            ]
                            if new_lines and sum(nl in content for nl in new_lines) / len(new_lines) >= 0.8:
                                return modified  # already applied
                    logger.warning("test_patch apply failed in %s", workspace)
                    return []
        finally:
            os.unlink(pf.name)
        return modified

    def _restore_test_files(self, workspace: str, files: list[str]) -> None:
        """Restore test files modified by test_patch."""
        if not files:
            return
        try:
            subprocess.run(
                ["git", "checkout", "--"] + files,
                cwd=workspace, capture_output=True, timeout=30,
            )
        except Exception:
            pass

    def _check_success_via_tests(
        self,
        workspace: str,
        fail_to_pass: list[str],
        test_patch: str | None = None,
    ) -> bool:
        """Run FAIL_TO_PASS tests in workspace; return True iff all pass.

        Handles two test ID formats found in SWE-bench Lite:
        - Pytest format (astropy, matplotlib, …): "path/to/test.py::Class::method"
        - Unittest format (django): "test_method (module.Class)"

        test_patch: if provided, injected into workspace before running tests
        (FAIL_TO_PASS tests don't exist in the base repo; SWEBench adds them).
        """
        if not fail_to_pass or not workspace:
            return False

        # Use Python 3.9 which is compatible with Django 3.x/4.x, sympy, etc.
        python = self._swebench_python()

        # Inject test_patch before running tests
        modified_files: list[str] = []
        if test_patch:
            modified_files = self._apply_test_patch(workspace, test_patch)
            if not modified_files:
                # Running an existing test class without the benchmark test
                # patch can pass on the untouched base commit and create a
                # false recovery.
                logger.warning(
                    "FAIL_TO_PASS check rejected: test patch was not applied in %s",
                    workspace,
                )
                return False

        try:
            return self._run_fail_to_pass_tests(workspace, fail_to_pass, python)
        finally:
            # Always restore test files after evaluation
            self._restore_test_files(workspace, modified_files)

    def _run_fail_to_pass_tests(self, workspace: str, fail_to_pass: list[str], python: str) -> bool:
        """Execute FAIL_TO_PASS tests with the appropriate runner."""
        pytest_ids, unittest_ids = self._classify_test_ids(fail_to_pass)

        # Run pytest-format tests
        if pytest_ids:
            src_dir = Path(workspace) / "src"
            pythonpath = f"{src_dir}:{workspace}" if src_dir.is_dir() else workspace
            env = {**os.environ, "PYTHONPATH": pythonpath}
            try:
                result = subprocess.run(
                    [python, "-m", "pytest"] + pytest_ids + [
                        "-x", "-q", "--tb=no", "--no-header",
                        "-W", "ignore::DeprecationWarning",
                    ],
                    cwd=workspace,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    env=env,
                )
                logger.debug(
                    "pytest returncode=%d tail=%s",
                    result.returncode, (result.stdout + result.stderr)[-200:],
                )
                if result.returncode != 0:
                    return False
            except subprocess.TimeoutExpired:
                logger.warning("pytest check timed out in %s", workspace)
                return False
            except Exception as exc:
                logger.warning("pytest check error in %s: %s", workspace, exc)
                return False

        # Run unittest-format tests (Django: "test_method (module.tests.ClassName)")
        if unittest_ids:
            # Extract module path for Django's runtests.py.
            # unittest_ids are already transformed to dotted format by _classify_test_ids:
            # "test_method (module.tests.ClassName)" → "module.tests.ClassName.test_method"
            # We need "module.tests.ClassName" (drop the last component) for runtests.py.
            django_modules = set()
            for uid in unittest_ids:
                parts = uid.split(".")
                if len(parts) >= 2:
                    django_modules.add(".".join(parts[:-1]))  # e.g. "delete.tests.FastDeleteTests"
                else:
                    django_modules.add(parts[0])

            tests_dir = Path(workspace) / "tests"
            runtests = tests_dir / "runtests.py"
            if runtests.exists() and django_modules:
                env = {**os.environ, "PYTHONPATH": workspace}
                try:
                    result = subprocess.run(
                        [python, "runtests.py", "--verbosity", "1",
                         "--settings", "test_sqlite", "--parallel", "1"]
                        + sorted(django_modules),
                        cwd=str(tests_dir),
                        capture_output=True,
                        text=True,
                        timeout=180,
                        env=env,
                    )
                    logger.debug(
                        "Django runtests returncode=%d tail=%s",
                        result.returncode, (result.stdout + result.stderr)[-200:],
                    )
                    return result.returncode == 0
                except subprocess.TimeoutExpired:
                    logger.warning("Django runtests timed out in %s", workspace)
                    return False
                except Exception as exc:
                    logger.warning("Django runtests error in %s: %s", workspace, exc)
                    return False

            # Fallback: -m unittest
            for test_cwd in [workspace, str(tests_dir)]:
                if not Path(test_cwd).is_dir():
                    continue
                env = {
                    **os.environ,
                    "PYTHONPATH": ":".join(filter(None, [
                        test_cwd, workspace, os.environ.get("PYTHONPATH", ""),
                    ])),
                }
                try:
                    result = subprocess.run(
                        [python, "-m", "unittest"] + unittest_ids,
                        cwd=test_cwd, capture_output=True, text=True, timeout=180, env=env,
                    )
                    if result.returncode == 5:
                        continue
                    return result.returncode == 0
                except subprocess.TimeoutExpired:
                    return False
                except Exception:
                    continue
            logger.warning("unittest: no tests collected for %s in %s", unittest_ids, workspace)
            return False

        return True  # all test groups passed

    def _check_pass_to_pass_tests(
        self,
        workspace: str,
        pass_to_pass: list[str],
        max_tests: int = 50,
    ) -> bool:
        """Run a sample of PASS_TO_PASS tests; return True iff all still pass.

        Official SWE-bench requires these pre-existing tests to keep passing after
        the patch (regression check). We cap at max_tests=50 to limit eval time.
        Tests that can't be found (returncode 5) are treated as passed (not a regression).
        """
        if not pass_to_pass or not workspace:
            return True

        python = self._swebench_python()
        sampled = pass_to_pass[:max_tests]
        pytest_ids, unittest_ids = self._classify_test_ids(sampled)

        if pytest_ids:
            src_dir = Path(workspace) / "src"
            pythonpath = f"{src_dir}:{workspace}" if src_dir.is_dir() else workspace
            env = {**os.environ, "PYTHONPATH": pythonpath}
            try:
                result = subprocess.run(
                    [python, "-m", "pytest"] + pytest_ids + [
                        "-q", "--tb=no", "--no-header",
                        "-W", "ignore::DeprecationWarning",
                    ],
                    cwd=workspace,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    env=env,
                )
                logger.debug(
                    "PTP pytest returncode=%d tail=%s",
                    result.returncode, (result.stdout + result.stderr)[-300:],
                )
                if result.returncode not in (0, 5):  # 5 = no tests collected
                    return False
            except subprocess.TimeoutExpired:
                logger.warning("PASS_TO_PASS pytest timed out in %s", workspace)
                return False
            except Exception as exc:
                logger.warning("PASS_TO_PASS pytest error: %s", exc)
                return False

        if unittest_ids:
            django_modules: set[str] = set()
            for uid in unittest_ids:
                # unittest_ids are in dotted format (already transformed by _classify_test_ids)
                parts = uid.split(".")
                if len(parts) >= 2:
                    django_modules.add(".".join(parts[:-1]))
                else:
                    django_modules.add(parts[0])

            tests_dir = Path(workspace) / "tests"
            runtests = tests_dir / "runtests.py"
            if runtests.exists() and django_modules:
                env = {**os.environ, "PYTHONPATH": workspace}
                try:
                    result = subprocess.run(
                        [python, "runtests.py", "--verbosity", "0",
                         "--settings", "test_sqlite", "--parallel", "1"]
                        + sorted(django_modules),
                        cwd=str(tests_dir),
                        capture_output=True,
                        text=True,
                        timeout=300,
                        env=env,
                    )
                    logger.debug(
                        "PTP Django runtests returncode=%d tail=%s",
                        result.returncode, (result.stdout + result.stderr)[-300:],
                    )
                    if result.returncode != 0:
                        return False
                except subprocess.TimeoutExpired:
                    logger.warning("PASS_TO_PASS Django runtests timed out in %s", workspace)
                    return False
                except Exception as exc:
                    logger.warning("PASS_TO_PASS Django runtests error: %s", exc)
                    return False

        return True

    def _check_success_via_finished(self, conversation) -> bool:
        """Legacy check: FINISHED status means agent declared completion (not test pass)."""
        from openhands.sdk.conversation import ConversationExecutionStatus
        state = getattr(conversation, "state", None)
        if state is None:
            return False
        return state.execution_status == ConversationExecutionStatus.FINISHED

    def _check_success(self, conversation) -> bool:
        """Alias kept for backwards compatibility; prefer _check_success_via_finished."""
        return self._check_success_via_finished(conversation)

    def _capture_final_patch(self, workspace: str) -> str:
        """Run git diff HEAD in the workspace to get the final code patch.

        Returns empty string if workspace is not a git repo or git is unavailable.
        """
        try:
            result = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.stdout if result.returncode == 0 else ""
        except Exception as e:
            logger.debug("Could not capture git diff in %s: %s", workspace, e)
            return ""
