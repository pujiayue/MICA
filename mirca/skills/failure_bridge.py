"""
Bridges MIRCA's ErrorLocatorAgent output → skill refinement loop.
Inspired by MemSkill Designer's CaseCollector + EvolutionSnapshotManager pattern.

Flow:
  ErrorLocatorAgent produces FailureCase records
  → FailureCaseCollector accumulates them with a rolling window
  → SkillEvolver clusters failures and calls LLM to propose skill updates
  → EvolutionSnapshotManager tracks best library version, enables rollback
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .embedding_service import EmbeddingService, MockEmbeddingService
from .gene_model import Gene
from .llm_client import LLMClient, MockLLMClient
from .skill_model import CodingSkill, SkillLibrary, SkillMetadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MISignal — mechanistic interpretability probe results for one error step
# ---------------------------------------------------------------------------

@dataclass
class MISignal:
    """Quantitative MI evidence collected at the error step of a failed trajectory."""
    step_id: str
    attention_to_goal: float    # 0–1; low (<0.3) = model drifted from task goal
    logits_entropy: float       # nats; high (>3.0) = model uncertain about next token
    hidden_anomaly_score: float # 0–1; high = hidden-state deviation from success baseline
    probe_mock: bool = False    # True if real vLLM-Hook was unavailable

    def interpret(self) -> str:
        """Return a human-readable interpretation of the MI signal."""
        signals = []
        if self.attention_to_goal < 0.3:
            signals.append(
                f"attention_to_goal={self.attention_to_goal:.2f} (LOW → goal drift)"
            )
        else:
            signals.append(f"attention_to_goal={self.attention_to_goal:.2f} (normal)")
        if self.logits_entropy > 3.0:
            signals.append(
                f"logits_entropy={self.logits_entropy:.2f} (HIGH → uncertain)"
            )
        else:
            signals.append(f"logits_entropy={self.logits_entropy:.2f} (confident)")
        if self.hidden_anomaly_score > 0.6:
            signals.append(
                f"hidden_anomaly={self.hidden_anomaly_score:.2f} (HIGH → abnormal repr)"
            )
        else:
            signals.append(
                f"hidden_anomaly={self.hidden_anomaly_score:.2f} (normal repr)"
            )
        suffix = " [mock]" if self.probe_mock else ""
        return "; ".join(signals) + suffix


# ---------------------------------------------------------------------------
# FailureCase — maps one ErrorLocatorAgent output to the format needed here
# ---------------------------------------------------------------------------

@dataclass
class FailureCase:
    """Represents one failed trajectory with its located error step."""
    trajectory_id: str
    task_id: str
    task_description: str
    error_step_id: Optional[str]
    error_type: Optional[str]     # e.g., "missing_context", "wrong_tool_use"
    failed_action: Optional[str]  # the action at the error step
    fail_count: int = 1
    epoch: int = 0
    mi_signal: Optional[MISignal] = None  # MI probe results at error step

    def get_embedding_text(self) -> str:
        return f"{self.error_type or ''} {self.task_description[:300]}"


# ---------------------------------------------------------------------------
# FailureCaseCollector (MemSkill CaseCollector equivalent)
# ---------------------------------------------------------------------------

class FailureCaseCollector:
    """
    Rolling-window pool of FailureCases.
    Deduplicates by task_id and increments fail_count on re-occurrence.
    """

    def __init__(self, window_epochs: int = 10, pool_size: int = 100):
        self._pool: dict[str, FailureCase] = {}  # keyed by task_id
        self.window_epochs = window_epochs
        self.pool_size = pool_size
        self.latest_epoch: Optional[int] = None
        self._lock = threading.RLock()

    def add(self, case: FailureCase) -> None:
        with self._lock:
            key = case.task_id
            existing = self._pool.get(key)
            if existing is not None:
                existing.fail_count += 1
                existing.epoch = case.epoch
                existing.error_type = case.error_type or existing.error_type
                existing.error_step_id = case.error_step_id or existing.error_step_id
            else:
                self._pool[key] = case
            self.latest_epoch = case.epoch
            self._prune()

    def _prune(self) -> None:
        if self.latest_epoch is not None and self.window_epochs > 0:
            cutoff = self.latest_epoch - self.window_epochs
            self._pool = {k: v for k, v in self._pool.items() if v.epoch >= cutoff}
        if len(self._pool) > self.pool_size:
            sorted_keys = sorted(
                self._pool.keys(),
                key=lambda k: (self._pool[k].epoch, self._pool[k].fail_count),
                reverse=True,
            )
            self._pool = {k: self._pool[k] for k in sorted_keys[: self.pool_size]}

    def get_all(self) -> list[FailureCase]:
        with self._lock:
            self._prune()
            return list(self._pool.values())

    def clear(self) -> None:
        with self._lock:
            self._pool.clear()

    def __len__(self) -> int:
        return len(self._pool)


# ---------------------------------------------------------------------------
# EvolutionSnapshotManager (MemSkill equivalent, simplified)
# ---------------------------------------------------------------------------

@dataclass
class LibrarySnapshot:
    stage_id: int
    library_dict: dict[str, Any]
    reward: float  # proxy: fraction of tasks that improved


class EvolutionSnapshotManager:
    """
    Tracks SkillLibrary snapshots across evolution stages.
    Always evolves from the best snapshot; rolls back if no improvement.
    """

    def __init__(self):
        self.snapshots: list[LibrarySnapshot] = []
        self.best_idx: int = -1
        self.consecutive_no_improvement: int = 0

    def add_snapshot(self, library: SkillLibrary, reward: float) -> bool:
        """Returns True if this is the new best."""
        stage_id = len(self.snapshots)
        snap = LibrarySnapshot(
            stage_id=stage_id,
            library_dict=library.to_dict(),
            reward=reward,
        )
        self.snapshots.append(snap)
        if self.best_idx < 0 or reward > self.snapshots[self.best_idx].reward:
            self.best_idx = stage_id
            self.consecutive_no_improvement = 0
            logger.info("SnapshotManager: new best at stage %d (reward=%.3f)", stage_id, reward)
            return True
        self.consecutive_no_improvement += 1
        logger.info(
            "SnapshotManager: stage %d not improved (reward=%.3f, best=%.3f, no-improve=%d)",
            stage_id, reward, self.snapshots[self.best_idx].reward,
            self.consecutive_no_improvement,
        )
        return False

    def get_best_library(self) -> Optional[SkillLibrary]:
        if self.best_idx < 0:
            return None
        return SkillLibrary.from_dict(self.snapshots[self.best_idx].library_dict)

    def should_stop(self, patience: int = 3, max_stages: int = 10) -> bool:
        return (
            self.consecutive_no_improvement >= patience
            or len(self.snapshots) >= max_stages
        )


# ---------------------------------------------------------------------------
# SkillEvolver — clusters failures, calls LLM to refine skills
# ---------------------------------------------------------------------------

_EVOLVE_SYSTEM = """\
You are evolving a coding skills knowledge base by analysing failure patterns
using both behavioral signals and mechanistic interpretability (MI) probe data.

INPUT FORMAT
  1. Current skill list (name + summary)
  2. Clustered failure cases. Each case may carry MI probe signals at the error step:
       attention_to_goal     : 0–1  (low <0.30  → model drifted from task goal)
       logits_entropy        : nats (high >3.0   → model uncertain about next token)
       hidden_anomaly_score  : 0–1  (high >0.60  → hidden-state deviation from baseline)
     These signals are marked [mock] when the vLLM-Hook probe was unavailable.

INTERPRETATION RULES — encode MI patterns into skill content:
  • attention_to_goal < 0.30  → "goal drift": add step "re-read task description and
    explicitly restate the current objective before taking the next action"
  • logits_entropy > 3.0      → "decision uncertainty": add step "enumerate ≥2
    alternative approaches and select the one best aligned with task requirements"
  • hidden_anomaly_score > 0.60 → "state anomaly": add step "validate intermediate
    state (run relevant tests, inspect key variables) before proceeding"

MI-AWARE SKILL CONTENT TEMPLATE (use for new or refined skills):
  ## When to apply
  [behavioral trigger description]
  ## MI signal indicators (behavioral proxies for Act Agent)
  - Repeating actions without progress → re-read task (goal drift proxy)
  - Uncertain about multiple equally valid paths → enumerate alternatives (entropy proxy)
  - Unexpected intermediate results → validate state (anomaly proxy)
  ## Steps
  1. ...
  2. ...
  ## AVOID
  - [concrete failure pattern to avoid, derived from error cases]
  - [another specific AVOID warning]

GENE FIELDS (required in every new_skill and refinement):
  gene: {
    "keywords": ["3-8 short trigger terms matching task context"],
    "summary": "1 sentence ≤120 chars: when/why this activates",
    "strategy": ["3-6 imperative steps ≤130 chars each, NO background prose"],
    "avoid": ["2-4 concrete AVOID warnings ≤110 chars, from real failure patterns"]
  }

  Gene principles (arXiv:2604.15097): strategy+avoid provide 10× higher control
  density than document prose. AVOID warnings are the single highest-signal element.
  Each avoid item must be: specific, actionable, derived from the failure cases above.

OUTPUT — a JSON object with exactly one proposed update:
{
  "action": "add" | "refine" | "no_change",
  "skill_name": "...",
  "new_skill": {"name":"...","document":"...","content":"...","actions":[...],
                "gene": {"keywords":[...],"summary":"...","strategy":[...],"avoid":[...]}},
  "refinement": {"document":"...","content":"...",
                 "gene": {"keywords":[...],"summary":"...","strategy":[...],"avoid":[...]}},
  "reasoning": "...",
  "mi_insight": "..."
}
Only one of new_skill / refinement is needed depending on action.
"""

_EVOLVE_PROMPT = """\
Current skills ({n_skills} total):
{skills_summary}

Recent failure clusters (with MI signals where available):
{failures_summary}

Based on the failure patterns and any MI signals above, propose one skill update
(add / refine / no_change). Reference the MI signals explicitly in your reasoning
and mi_insight fields.
"""


class SkillEvolver:
    """
    Analyses failure cases → proposes skill library updates via LLM.
    Inspired by MemSkill Designer.run_evolution().
    """

    def __init__(
        self,
        llm: LLMClient | MockLLMClient,
        embed_service: EmbeddingService | MockEmbeddingService,
        num_clusters: int = 3,
        samples_per_cluster: int = 2,
    ):
        self.llm = llm
        self.embed = embed_service
        self.num_clusters = num_clusters
        self.samples_per_cluster = samples_per_cluster
        self.snapshot_manager = EvolutionSnapshotManager()

    def _cluster_failures(
        self, cases: list[FailureCase]
    ) -> dict[int, list[FailureCase]]:
        from sklearn.cluster import KMeans

        if len(cases) <= self.num_clusters:
            return {i: [c] for i, c in enumerate(cases)}
        texts = [c.get_embedding_text() for c in cases]
        vecs = self.embed.encode(texts)
        n = min(self.num_clusters, len(cases))
        km = KMeans(n_clusters=n, random_state=42, n_init=10)
        labels = km.fit_predict(vecs)
        clusters: dict[int, list[FailureCase]] = {}
        for i, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(cases[i])
        return clusters

    def _sample_cases(
        self, clusters: dict[int, list[FailureCase]]
    ) -> list[FailureCase]:
        sampled: list[FailureCase] = []
        for cluster_cases in clusters.values():
            sorted_c = sorted(cluster_cases, key=lambda c: -c.fail_count)
            sampled.extend(sorted_c[: self.samples_per_cluster])
        return sampled

    def _format_skills(self, library: SkillLibrary) -> str:
        """Show all skills with source_repo tag so LLM can see coverage gaps."""
        lines = []
        for s in library.get_all():
            repo_tag = f" [{s.source_repo}]" if s.source_repo else ""
            lines.append(f"- {s.name}{repo_tag}: {s.document[:120]}")
        return "\n".join(lines) if lines else "(empty)"

    def _format_failures(self, cases: list[FailureCase]) -> str:
        lines = []
        for c in cases[:12]:
            mi_str = ""
            if c.mi_signal is not None:
                mi_str = f"\n    MI signals: {c.mi_signal.interpret()}"
            # Include task_id so LLM can see which repo/benchmark is failing
            lines.append(
                f"- task_id={c.task_id}, error_type={c.error_type}, "
                f"failed_action={str(c.failed_action)[:80]!r}, "
                f"fail_count={c.fail_count}{mi_str}"
            )
        return "\n".join(lines)

    def propose_update(
        self, library: SkillLibrary, case_collector: FailureCaseCollector
    ) -> Optional[dict]:
        """
        Run one evolution step: cluster failures, call LLM, return proposal dict.
        Returns None if no failures to analyse.
        """
        cases = case_collector.get_all()
        if not cases:
            logger.info("SkillEvolver: no failure cases — skipping evolution")
            return None

        clusters = self._cluster_failures(cases)
        sampled = self._sample_cases(clusters)

        prompt = _EVOLVE_PROMPT.format(
            n_skills=len(library),
            skills_summary=self._format_skills(library),
            failures_summary=self._format_failures(sampled),
        )
        result = self.llm.extract_json(prompt, system=_EVOLVE_SYSTEM)
        if not isinstance(result, dict):
            logger.warning("SkillEvolver: LLM returned no valid JSON")
            return None
        logger.info("SkillEvolver: proposal action=%s", result.get("action"))
        return result

    @staticmethod
    def _append_mi_insight(content: str, mi_insight: str) -> str:
        """Append MI insight footnote to skill content if not already present."""
        if not mi_insight or "## MI insight" in content:
            return content
        suffix = f"\n\n## MI insight\n{mi_insight[:400]}"
        return (content + suffix)[:2000]

    def apply_proposal(
        self,
        library: SkillLibrary,
        proposal: dict,
        case_collector: Optional["FailureCaseCollector"] = None,
    ) -> bool:
        """Apply the LLM proposal to the library in-place. Returns True if changed."""
        action = proposal.get("action", "no_change")
        mi_insight = str(proposal.get("mi_insight", "")).strip()

        if action == "add":
            new_data = proposal.get("new_skill", {})
            if not new_data.get("name"):
                return False
            raw_content = str(new_data.get("content", ""))[:1500]
            enriched = self._append_mi_insight(raw_content, mi_insight)
            gene = _parse_gene_from_proposal(new_data)
            # Infer source_repo/benchmark from failure cases in pool
            src_repo, src_bench = _infer_source_from_cases(case_collector)
            skill = CodingSkill(
                name=str(new_data["name"])[:80],
                document=str(new_data.get("document", ""))[:500],
                content=enriched,
                actions=list(new_data.get("actions", [])),
                metadata=SkillMetadata(
                    skill_type="functional",
                    source_repo=src_repo,
                    source_benchmark=src_bench,
                ),
                gene=gene,
            )
            library.add(skill)
            logger.info("SkillEvolver applied: ADD '%s' (repo=%s, mi=%s, gene=%s)",
                        skill.name, src_repo, bool(mi_insight), gene is not None)
            return True

        if action == "refine":
            name = proposal.get("skill_name", "")
            existing = library.get_by_name(name)
            if existing is None:
                logger.warning("SkillEvolver: refine target '%s' not found", name)
                return False
            refinement = proposal.get("refinement", {})
            if "document" in refinement:
                existing.document = str(refinement["document"])[:500]
            if "content" in refinement:
                raw_content = str(refinement["content"])[:1500]
                existing.content = self._append_mi_insight(raw_content, mi_insight)
            elif mi_insight:
                existing.content = self._append_mi_insight(existing.content, mi_insight)
            gene = _parse_gene_from_proposal(refinement)
            if gene is not None:
                existing.gene = gene
            logger.info("SkillEvolver applied: REFINE '%s' (mi_insight=%s, gene=%s)",
                        name, bool(mi_insight), gene is not None)
            return True

        logger.info("SkillEvolver: no_change proposed")
        return False

    def evolve(
        self,
        library: SkillLibrary,
        case_collector: FailureCaseCollector,
        reward: float = 0.0,
        rounds: int = 1,
    ) -> SkillLibrary:
        """
        Full evolution step (supports multiple rounds).

        Each round:
          1. Add current library to snapshots.
          2. Propose update from failures.
          3. Apply if valid.
        Returns final evolved library.  `rounds` controls how many proposals
        are made; use rounds>1 to fill multiple coverage gaps in one call.
        """
        evolved = SkillLibrary.from_dict(library.to_dict())
        self.snapshot_manager.add_snapshot(evolved, reward)

        for r in range(rounds):
            proposal = self.propose_update(evolved, case_collector)
            if proposal is None:
                break
            action = proposal.get("action", "no_change")
            if action == "no_change":
                logger.info("SkillEvolver round %d/%d: no_change — stopping", r + 1, rounds)
                break
            self.apply_proposal(evolved, proposal, case_collector)
            logger.info("SkillEvolver round %d/%d done: %d skills", r + 1, rounds, len(evolved))

        return evolved


def _parse_gene_from_proposal(data: dict) -> Gene | None:
    """Extract Gene from a proposal dict's 'gene' subfield. Returns None if absent/invalid."""
    gene_raw = data.get("gene")
    if not isinstance(gene_raw, dict):
        return None
    keywords = list(gene_raw.get("keywords", []))
    summary = str(gene_raw.get("summary", "")).strip()
    strategy = [str(s) for s in gene_raw.get("strategy", []) if s]
    avoid = [str(a) for a in gene_raw.get("avoid", []) if a]
    if not strategy:
        return None
    return Gene(keywords=keywords, summary=summary, strategy=strategy, avoid=avoid)


def _infer_source_from_cases(
    case_collector: Optional["FailureCaseCollector"],
) -> tuple[str, str]:
    """Infer dominant source_repo and source_benchmark from failure case pool."""
    if case_collector is None:
        return "", ""
    from collections import Counter
    from .skill_model import infer_repo_from_query

    repo_counts: Counter = Counter()
    bench_counts: Counter = Counter()
    for case in case_collector.get_all():
        repo = infer_repo_from_query(case.task_id)
        if repo:
            repo_counts[repo] += 1
        # Infer benchmark from task_id pattern
        tid = case.task_id.lower()
        if "__" in tid and "-" in tid:
            bench_counts["swebench_lite"] += 1
        elif "tau" in tid or "airline" in tid:
            bench_counts["tau_bench_airline"] += 1
        elif "intercode" in tid or "bash" in tid:
            bench_counts["intercode_bash"] += 1

    top_repo = repo_counts.most_common(1)[0][0] if repo_counts else ""
    top_bench = bench_counts.most_common(1)[0][0] if bench_counts else ""
    return top_repo, top_bench
