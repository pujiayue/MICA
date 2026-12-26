"""
GEP (Gene Evolution Protocol) bridge for MIRCA.

Ports evolver's core mechanisms to Python, integrated with MIRCA's MI probe signals.

GEP cycle (arXiv:2604.15097):
  Scan (extract signals) → Match (genes by signals_match) → Inject (compact Gene block)
  → Execute → Record (append Event) → Mutate/Solidify (update Gene store)

Key insight: control-dense Gene objects (~230 tokens) outperform verbose Skill documents
(~2500 tokens) because the model's inference budget is better spent on ordered strategy
steps and AVOID warnings than background prose.

Design:
  MIRCASignalExtractor — multi-layer signal extraction (regex + keyword score + MI probes)
  GEPEventStore       — append-only JSONL event log, atomic writes
  GEPGeneRegistry     — signal-based gene matching + stability tracking from event history
  GEPGeneMutator      — LLM-driven AVOID/strategy update from failure events
  GEPRuntime          — orchestrates the full scan→match→record→mutate cycle
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .gene_model import Gene
from .llm_client import LLMClient, MockLLMClient
from ..utils.logging import get_logger

logger = get_logger("mirca.gep_bridge")


# ---------------------------------------------------------------------------
# Signal profiles ported from evolver/src/gep/signals.js (Layer 2)
# ---------------------------------------------------------------------------

_SIGNAL_PROFILES: dict[str, dict] = {
    "perf_bottleneck": {
        "keywords": {
            "slow": 3, "timeout": 4, "timed out": 4, "latency": 3, "bottleneck": 5,
            "hung": 3, "freeze": 3, "oom": 5, "out of memory": 5, "performance": 2,
        },
        "threshold": 6,
    },
    "capability_gap": {
        "keywords": {
            "not supported": 5, "cannot": 1, "unsupported": 4, "not implemented": 5,
            "no way to": 3, "missing feature": 5, "not available": 3,
        },
        "threshold": 5,
    },
    "recurring_error": {
        "keywords": {
            "error": 1, "exception": 2, "failed": 1, "crash": 4,
            "again": 1, "still": 1, "keeps": 2, "repeatedly": 4,
            "same error": 5, "still failing": 5, "not fixed": 4,
        },
        "threshold": 7,
    },
    "tool_bypass": {
        "keywords": {
            "subprocess": 3, "shell": 2, "workaround": 3, "hack": 2, "manual": 1,
        },
        "threshold": 6,
    },
    "evolution_stagnation": {
        "keywords": {
            "no change": 4, "same result": 4, "stuck": 3, "plateau": 4,
            "stagnant": 5, "no progress": 5, "nothing new": 4,
        },
        "threshold": 6,
    },
}


# ---------------------------------------------------------------------------
# MIRCASignalExtractor
# ---------------------------------------------------------------------------

class MIRCASignalExtractor:
    """
    Multi-layer signal extraction adapted from evolver's signals.js.

    Layers:
      1. Regex patterns — deterministic, 0ms
      2. Keyword scoring — statistical, 0ms
      3. MI probe signals — MIRCA-specific (logits entropy, attention, hidden anomaly)
    """

    # MI probe thresholds
    MI_HIGH_ENTROPY_THRESHOLD = 3.0
    MI_LOW_ATTENTION_THRESHOLD = 0.3
    MI_HIGH_ANOMALY_THRESHOLD = 0.6

    def extract(
        self,
        task_description: str = "",
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        mi_signal: Optional[dict] = None,
    ) -> list[str]:
        """
        Extract signals from task context + optional MI probe data.

        Args:
            task_description: task text or trajectory excerpt
            error_type: e.g. "wrong_tool_use", "missing_context", "timeout"
            error_message: stderr / exception text
            mi_signal: dict with keys logits_entropy, attention_to_goal, hidden_anomaly_score

        Returns:
            Deduplicated list of signal strings
        """
        corpus = " ".join(filter(None, [task_description, error_type, error_message]))
        lower = corpus.lower()

        signals: set[str] = set()

        # Layer 1: Regex
        signals.update(self._regex_signals(lower, error_type, error_message))

        # Layer 2: Keyword scoring
        signals.update(self._keyword_score_signals(lower))

        # Layer 3: MI probe signals
        if mi_signal:
            signals.update(self._mi_signals(mi_signal))

        if not signals:
            signals.add("stable_success_plateau")

        return sorted(signals)

    # ---- Layer 1: Regex -------------------------------------------------------

    def _regex_signals(
        self,
        lower: str,
        error_type: Optional[str],
        error_message: Optional[str],
    ) -> list[str]:
        sigs = []
        if error_type or error_message:
            sigs.append("log_error")

        # Map error types to signals
        if error_type:
            et = error_type.lower()
            if "timeout" in et:
                sigs.append("perf_bottleneck")
            if "tool" in et or "action" in et:
                sigs.append("tool_bypass")
            if "context" in et or "missing" in et:
                sigs.append("capability_gap")
            if "loop" in et or "repeat" in et or "exhausted" in et:
                sigs.append("recurring_error")
            sigs.append(f"error_type:{et}")

        if error_message:
            msg_lower = error_message.lower()
            if any(kw in msg_lower for kw in ("typeerror", "attributeerror", "referenceerror")):
                sigs.append("python_exception")
            if any(kw in msg_lower for kw in ("timeout", "timed out", "deadline")):
                sigs.append("perf_bottleneck")
            if "permission denied" in msg_lower or "access denied" in msg_lower:
                sigs.append("permission_error")

        # Performance / capability signals from task description
        if re.search(r"\b(slow|timed?\s*out|latency|bottleneck|oom|out of memory)\b", lower):
            sigs.append("perf_bottleneck")
        if re.search(r"\b(not supported|unsupported|not implemented|no way to)\b", lower):
            sigs.append("capability_gap")

        return sigs

    # ---- Layer 2: Keyword scoring -----------------------------------------------

    def _keyword_score_signals(self, lower: str) -> list[str]:
        scored = []
        for signal_name, profile in _SIGNAL_PROFILES.items():
            total = 0
            for kw, weight in profile["keywords"].items():
                count = lower.count(kw)
                total += count * weight
            if total >= profile["threshold"]:
                scored.append(signal_name)
        return scored

    # ---- Layer 3: MI probe signals -----------------------------------------------

    def _mi_signals(self, mi: dict) -> list[str]:
        sigs = []
        entropy = mi.get("logits_entropy", 0.0)
        attention = mi.get("attention_to_goal", 1.0)
        anomaly = mi.get("hidden_anomaly_score", 0.0)

        if entropy > self.MI_HIGH_ENTROPY_THRESHOLD:
            sigs.append("mi_high_entropy")
            sigs.append(f"mi_entropy:{entropy:.2f}")
        if attention < self.MI_LOW_ATTENTION_THRESHOLD:
            sigs.append("mi_goal_drift")
            sigs.append(f"mi_attention:{attention:.2f}")
        if anomaly > self.MI_HIGH_ANOMALY_THRESHOLD:
            sigs.append("mi_hidden_anomaly")

        return sigs


# ---------------------------------------------------------------------------
# GEPEventStore — append-only JSONL event log with atomic writes
# ---------------------------------------------------------------------------

@dataclass
class GEPEvent:
    event_id: str
    timestamp: str
    gene_asset_id: str
    signals_matched: list[str]
    task_id: str
    outcome_status: str           # "success" | "failed" | "unknown"
    outcome_score: float = 0.0
    error_type: Optional[str] = None
    mi_evidence: dict = field(default_factory=dict)
    mutation_applied: bool = False

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "gene_asset_id": self.gene_asset_id,
            "signals_matched": self.signals_matched,
            "task_id": self.task_id,
            "outcome": {
                "status": self.outcome_status,
                "score": self.outcome_score,
                "error_type": self.error_type,
            },
            "mi_evidence": self.mi_evidence,
            "mutation_applied": self.mutation_applied,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GEPEvent":
        outcome = d.get("outcome", {})
        return cls(
            event_id=d.get("event_id", ""),
            timestamp=d.get("timestamp", ""),
            gene_asset_id=d.get("gene_asset_id", ""),
            signals_matched=d.get("signals_matched", []),
            task_id=d.get("task_id", ""),
            outcome_status=outcome.get("status", "unknown"),
            outcome_score=float(outcome.get("score", 0.0)),
            error_type=outcome.get("error_type"),
            mi_evidence=d.get("mi_evidence", {}),
            mutation_applied=d.get("mutation_applied", False),
        )


class GEPEventStore:
    """
    Append-only JSONL event log for GEP cycle tracking.
    Uses atomic rename for write safety.
    """

    def __init__(self, events_path: str | Path):
        self.events_path = Path(events_path)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: GEPEvent) -> None:
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        logger.debug("GEP event appended: %s gene=%s status=%s",
                     event.event_id, event.gene_asset_id, event.outcome_status)

    def load_recent(self, n: int = 50) -> list[GEPEvent]:
        if not self.events_path.exists():
            return []
        events = []
        try:
            with open(self.events_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        events.append(GEPEvent.from_dict(json.loads(line)))
                    except (json.JSONDecodeError, KeyError):
                        pass
        except OSError:
            pass
        return events[-n:]

    def load_for_gene(self, gene_asset_id: str, n: int = 20) -> list[GEPEvent]:
        all_events = self.load_recent(n=200)
        return [e for e in all_events if e.gene_asset_id == gene_asset_id][-n:]

    def make_event(
        self,
        gene_asset_id: str,
        signals_matched: list[str],
        task_id: str,
        outcome_status: str,
        outcome_score: float = 0.0,
        error_type: Optional[str] = None,
        mi_evidence: Optional[dict] = None,
    ) -> GEPEvent:
        return GEPEvent(
            event_id=f"evt_{uuid.uuid4().hex[:8]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            gene_asset_id=gene_asset_id,
            signals_matched=signals_matched,
            task_id=task_id,
            outcome_status=outcome_status,
            outcome_score=outcome_score,
            error_type=error_type,
            mi_evidence=mi_evidence or {},
        )


# ---------------------------------------------------------------------------
# GEPGeneRegistry — signal-based gene matching + stability from event history
# ---------------------------------------------------------------------------

@dataclass
class GEPGeneMatch:
    """A Gene matched by signal overlap, with its match score and stability."""
    gene: Gene
    name: str
    signal_overlap: list[str]
    match_score: float        # fraction of gene keywords found in signals
    stability: float          # 0.0–1.0; computed from event history


class GEPGeneRegistry:
    """
    Manages a collection of Genes with signal-based matching.

    Unlike FAISS-based retrieval, this uses O(N·K) string matching against
    extracted signals — deterministic, zero-latency, no embedding required.
    Used as a fast pre-filter before FAISS re-ranking.
    """

    def __init__(self, event_store: GEPEventStore):
        self._store = event_store
        self._entries: list[tuple[str, Gene]] = []  # (name, gene)

    def load_from_library(self, library_path: str | Path) -> int:
        """Load genes from a SkillLibrary JSON file. Returns count loaded."""
        path = Path(library_path)
        if not path.exists():
            logger.warning("GEPGeneRegistry: library not found at %s", path)
            return 0
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        skills = data.get("skills", [])
        self._entries = []
        for s in skills:
            gene_data = s.get("gene")
            if not gene_data:
                continue
            gene = Gene.from_dict(gene_data)
            name = s.get("name", gene.asset_id)
            self._entries.append((name, gene))
        logger.info("GEPGeneRegistry: loaded %d genes from %s", len(self._entries), path)
        return len(self._entries)

    def load_from_genes(self, genes: list[tuple[str, Gene]]) -> None:
        """Load directly from a list of (name, Gene) pairs."""
        self._entries = list(genes)

    def match(
        self,
        signals: list[str],
        top_k: int = 3,
        min_overlap: float = 0.15,
        task_text: str = "",
    ) -> list[GEPGeneMatch]:
        """
        Find genes whose keywords overlap with extracted signals OR task text.

        Two-pass scoring:
          Pass 1: keyword ↔ abstract signal name matching (exact + substring)
          Pass 2: keyword ↔ raw task text matching (direct substring lookup)

        Score = |matched keywords| / max(|keywords|, 1)
        """
        signal_set = {s.lower() for s in signals}
        # Include signal prefixes (e.g. "error_type:timeout" → "error_type")
        signal_prefixes = {s.split(":")[0].lower() for s in signals}
        task_lower = task_text.lower()

        results: list[GEPGeneMatch] = []
        for name, gene in self._entries:
            keywords_lower = [k.lower() for k in gene.keywords]
            matched = []
            for kw in keywords_lower:
                # Pass 1: match against abstract signal names
                if kw in signal_set or kw in signal_prefixes:
                    matched.append(kw)
                    continue
                # Pass 1b: substring match against any signal
                if any(kw in sig or sig in kw for sig in signal_set):
                    matched.append(kw)
                    continue
                # Pass 2: direct substring match in raw task text
                if task_lower and kw in task_lower:
                    matched.append(kw)

            if not keywords_lower:
                continue
            score = len(matched) / len(keywords_lower)
            if score < min_overlap:
                continue

            stability = self._compute_stability(gene.asset_id)
            results.append(GEPGeneMatch(
                gene=gene,
                name=name,
                signal_overlap=matched,
                match_score=score,
                stability=stability,
            ))

        # Sort by match_score desc, stability desc
        results.sort(key=lambda m: (-m.match_score, -m.stability))
        return results[:top_k]

    def _compute_stability(self, asset_id: str) -> float:
        """Compute stability from recent event history (0.0–1.0)."""
        events = self._store.load_for_gene(asset_id, n=20)
        if not events:
            return 0.5  # neutral prior
        successes = sum(1 for e in events if e.outcome_status == "success")
        return successes / len(events)


# ---------------------------------------------------------------------------
# GEPGeneMutator — LLM-driven gene mutation from failure events
# ---------------------------------------------------------------------------

_MUTATE_SYSTEM = """\
You are a Gene mutator for the GEP (Gene Evolution Protocol).

Your task: given a Gene that has been failing and recent failure events,
update its strategy and AVOID list to prevent recurring failures.

Rules:
- Keep keywords and summary unchanged unless critically wrong
- Only ADD concrete AVOID warnings derived from observed failures (≤4 total, ≤110 chars each)
- Only SHARPEN strategy steps (make them more specific, not vaguer) (≤6 steps, ≤130 chars each)
- Do NOT remove information; do NOT add generic platitudes
- Output ONLY valid JSON with fields: keywords, summary, strategy, avoid
"""

_MUTATE_PROMPT = """\
Gene (current):
{gene_json}

Recent failure events (last {n} failures):
{events_json}

Most common error types in failures: {error_types}

Update this Gene to prevent the observed failure patterns.
Return updated Gene JSON only.
"""

_SOLIDIFY_SYSTEM = """\
You are a Gene solidifier for the GEP (Gene Evolution Protocol).

Given a Gene with a strong success record, solidify it by:
- Distilling the most reliable strategy steps from successful paths
- Adding any AVOID warnings that distinguish success from failure cases
- Keeping it compact (≤300 total tokens)

Output ONLY valid JSON with fields: keywords, summary, strategy, avoid
"""


class GEPGeneMutator:
    """
    LLM-driven Gene mutation based on accumulated failure events.

    Called by GEPRuntime when a gene has >= MUTATION_THRESHOLD failures.
    """

    MUTATION_THRESHOLD = 3    # failures needed to trigger mutation
    SOLIDIFY_THRESHOLD = 5    # successes needed to solidify

    def __init__(self, llm: LLMClient | MockLLMClient):
        self._llm = llm

    def should_mutate(self, events: list[GEPEvent]) -> bool:
        failures = sum(1 for e in events if e.outcome_status == "failed")
        return failures >= self.MUTATION_THRESHOLD

    def should_solidify(self, events: list[GEPEvent]) -> bool:
        successes = sum(1 for e in events if e.outcome_status == "success")
        total = len(events)
        return successes >= self.SOLIDIFY_THRESHOLD and (total == 0 or successes / total >= 0.6)

    def mutate(self, gene: Gene, failure_events: list[GEPEvent]) -> Gene:
        """
        Update gene's AVOID list and strategy based on failure patterns.
        Returns a new Gene with updated asset_id.
        """
        failures = [e for e in failure_events if e.outcome_status == "failed"]
        if not failures:
            return gene

        error_types = [e.error_type for e in failures if e.error_type]
        error_type_summary = ", ".join(dict.fromkeys(error_types))[:200]

        events_summary = []
        for e in failures[-5:]:  # use 5 most recent failures
            events_summary.append({
                "task_id": e.task_id,
                "error_type": e.error_type,
                "signals": e.signals_matched[:5],
                "mi": {k: round(v, 3) for k, v in e.mi_evidence.items()} if e.mi_evidence else {},
            })

        prompt = _MUTATE_PROMPT.format(
            gene_json=json.dumps(gene.to_dict(), ensure_ascii=False, indent=2),
            n=len(failures),
            events_json=json.dumps(events_summary, ensure_ascii=False, indent=2),
            error_types=error_type_summary or "(unknown)",
        )

        raw = self._llm.chat(
            messages=[
                {"role": "system", "content": _MUTATE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
            temperature=0.1,
        )
        return self._parse_gene_response(raw, fallback=gene)

    def solidify(self, gene: Gene, success_events: list[GEPEvent]) -> Gene:
        """Solidify gene from successful execution patterns."""
        events_summary = [
            {"task_id": e.task_id, "signals": e.signals_matched[:5], "score": e.outcome_score}
            for e in success_events[-5:]
        ]
        prompt = (
            f"Gene (current):\n{json.dumps(gene.to_dict(), ensure_ascii=False, indent=2)}\n\n"
            f"Recent successes ({len(success_events)}):\n"
            f"{json.dumps(events_summary, ensure_ascii=False, indent=2)}\n\n"
            "Solidify this Gene. Output updated Gene JSON only."
        )
        raw = self._llm.chat(
            messages=[
                {"role": "system", "content": _SOLIDIFY_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
            temperature=0.0,
        )
        return self._parse_gene_response(raw, fallback=gene)

    def _parse_gene_response(self, raw: str, fallback: Gene) -> Gene:
        raw = raw.strip()
        # Strip <think>...</think> blocks (Qwen3 style)
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw.strip())
        # Find first {...} block if direct parse will fail
        if not raw.startswith("{"):
            m = re.search(r"\{[\s\S]*\}", raw)
            raw = m.group() if m else raw
        try:
            data = json.loads(raw)
            new_gene = Gene(
                keywords=data.get("keywords", fallback.keywords),
                summary=data.get("summary", fallback.summary),
                strategy=data.get("strategy", fallback.strategy),
                avoid=data.get("avoid", fallback.avoid),
            )
            logger.info("GEPGeneMutator: gene mutated %s → %s",
                        fallback.asset_id, new_gene.asset_id)
            return new_gene
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.warning("GEPGeneMutator: failed to parse LLM response (%s), keeping original", e)
            return fallback


# ---------------------------------------------------------------------------
# GEPRuntime — orchestrates the full GEP cycle
# ---------------------------------------------------------------------------

class GEPRuntime:
    """
    Main GEP runtime for MIRCA.

    Provides the full GEP cycle:
      1. scan()   — extract signals from task context + MI probes
      2. match()  — find genes by signal overlap (fast, no FAISS)
      3. inject() — format compact Gene block for Act Agent system prompt
      4. record() — append GEP Event to JSONL log
      5. evolve() — trigger gene mutation/solidification when thresholds are met

    Integration points:
      - Call scan() + match() before Act Agent task to get relevant genes
      - Call record() after task completion with outcome
      - Call evolve() (async/periodic) to update gene library from event history

    Usage example:
        runtime = GEPRuntime.create(
            library_path="data/skills/library_diverse.json",
            events_path="data/gep/events.jsonl",
            llm=llm_client,
        )
        signals = runtime.scan(task_description, error_type="missing_context")
        genes = runtime.match(signals)
        gene_block = runtime.format_for_injection(genes)
        # ... run Act Agent with gene_block prepended to system prompt ...
        runtime.record(genes[0].gene.asset_id, signals, task_id, "failed", score=0.0)
        runtime.maybe_evolve(genes[0].gene, library_path)
    """

    def __init__(
        self,
        event_store: GEPEventStore,
        registry: GEPGeneRegistry,
        mutator: GEPGeneMutator,
        library_path: Optional[str | Path] = None,
    ):
        self.event_store = event_store
        self.registry = registry
        self.mutator = mutator
        self.library_path = Path(library_path) if library_path else None
        self._extractor = MIRCASignalExtractor()
        self._last_task_text: str = ""  # cached for match() pass 2

    @classmethod
    def create(
        cls,
        library_path: str | Path,
        events_path: str | Path,
        llm: LLMClient | MockLLMClient,
    ) -> "GEPRuntime":
        """Factory: build a fully-wired GEPRuntime from paths."""
        event_store = GEPEventStore(events_path)
        registry = GEPGeneRegistry(event_store)
        registry.load_from_library(library_path)
        mutator = GEPGeneMutator(llm)
        return cls(event_store, registry, mutator, library_path=library_path)

    # ---- Cycle step 1: Scan ---------------------------------------------------

    def scan(
        self,
        task_description: str = "",
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        mi_signal: Optional[dict] = None,
    ) -> list[str]:
        """Extract signals from task context + optional MI probe data."""
        self._last_task_text = task_description  # cache for match() pass 2
        signals = self._extractor.extract(
            task_description=task_description,
            error_type=error_type,
            error_message=error_message,
            mi_signal=mi_signal,
        )
        logger.debug("GEPRuntime.scan: %d signals — %s", len(signals), signals[:6])
        return signals

    # ---- Cycle step 2: Match --------------------------------------------------

    def match(
        self,
        signals: list[str],
        top_k: int = 3,
        min_overlap: float = 0.15,
    ) -> list[GEPGeneMatch]:
        """
        Find genes matching extracted signals via keyword overlap.

        Uses the task text cached by the last scan() call for pass-2 direct
        keyword matching (gene keyword vs raw task text substring).
        """
        matches = self.registry.match(
            signals,
            top_k=top_k,
            min_overlap=min_overlap,
            task_text=self._last_task_text,
        )
        logger.debug("GEPRuntime.match: %d gene matches for signals %s",
                     len(matches), signals[:4])
        return matches

    # ---- Cycle step 3: Inject ------------------------------------------------

    def format_for_injection(
        self,
        matches: list[GEPGeneMatch],
        max_genes: int = 3,
        header: bool = True,
    ) -> str:
        """
        Format matched genes as a compact injection block for Act Agent system prompt.

        Each gene uses Gene.format_for_injection() (~150-350 chars).
        With max_genes=3 and average 250 chars, total ≈750 chars < 1K tokens.
        """
        if not matches:
            return ""

        parts = []
        if header:
            parts.append("## GEP Strategy Genes")
            parts.append(
                "The following distilled strategy genes apply to your current task. "
                "Follow their strategy steps and AVOID warnings precisely.\n"
            )

        for m in matches[:max_genes]:
            block = m.gene.format_for_injection(name=m.name)
            if m.stability < 0.4:
                block += f"\n[Note: stability={m.stability:.0%}, use with caution]"
            parts.append(block)
            parts.append("")

        parts.append("---")
        return "\n".join(parts)

    # ---- Cycle step 4: Record ------------------------------------------------

    def record(
        self,
        gene_asset_id: str,
        signals_matched: list[str],
        task_id: str,
        outcome_status: str,
        outcome_score: float = 0.0,
        error_type: Optional[str] = None,
        mi_evidence: Optional[dict] = None,
    ) -> GEPEvent:
        """Append a GEP Event to the event log."""
        event = self.event_store.make_event(
            gene_asset_id=gene_asset_id,
            signals_matched=signals_matched,
            task_id=task_id,
            outcome_status=outcome_status,
            outcome_score=outcome_score,
            error_type=error_type,
            mi_evidence=mi_evidence,
        )
        self.event_store.append(event)
        return event

    def record_no_match(
        self,
        signals: list[str],
        task_id: str,
        outcome_status: str,
        error_type: Optional[str] = None,
    ) -> GEPEvent:
        """Record an event when no gene was matched (useful for tracking uncovered patterns)."""
        return self.record(
            gene_asset_id="__no_match__",
            signals_matched=signals,
            task_id=task_id,
            outcome_status=outcome_status,
            error_type=error_type,
        )

    # ---- Cycle step 5: Mutate/Solidify ----------------------------------------

    def maybe_evolve(
        self,
        gene: Gene,
        library_path: Optional[str | Path] = None,
    ) -> Optional[Gene]:
        """
        Check event history for this gene and trigger mutation/solidification if thresholds met.

        Returns the updated Gene if mutation/solidification occurred, else None.
        Writes the updated gene back to library_path if provided.
        """
        events = self.event_store.load_for_gene(gene.asset_id)

        if self.mutator.should_mutate(events):
            logger.info("GEPRuntime: mutating gene %s (failures threshold met)", gene.asset_id)
            updated = self.mutator.mutate(gene, events)
            self._write_gene_update(gene.asset_id, updated, library_path or self.library_path)
            # Re-register updated gene
            self.registry._entries = [
                (n, updated if g.asset_id == gene.asset_id else g)
                for n, g in self.registry._entries
            ]
            return updated

        if self.mutator.should_solidify(events):
            successes = [e for e in events if e.outcome_status == "success"]
            logger.info("GEPRuntime: solidifying gene %s (%d successes)", gene.asset_id, len(successes))
            updated = self.mutator.solidify(gene, successes)
            self._write_gene_update(gene.asset_id, updated, library_path or self.library_path)
            self.registry._entries = [
                (n, updated if g.asset_id == gene.asset_id else g)
                for n, g in self.registry._entries
            ]
            return updated

        return None

    def _write_gene_update(
        self,
        old_asset_id: str,
        new_gene: Gene,
        library_path: Optional[Path],
    ) -> None:
        """Atomically update the gene in the library JSON file."""
        if not library_path:
            return
        lib_path = Path(library_path)
        if not lib_path.exists():
            return
        try:
            with open(lib_path, encoding="utf-8") as f:
                data = json.load(f)
            skills = data.get("skills", [])
            updated = False
            for skill in skills:
                gene_d = skill.get("gene")
                if gene_d and gene_d.get("asset_id") == old_asset_id:
                    skill["gene"] = new_gene.to_dict()
                    updated = True
                    break
            if not updated:
                logger.warning(
                    "GEPRuntime: gene %s not found in library %s, skipping write",
                    old_asset_id, lib_path,
                )
                return
            tmp = str(lib_path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, lib_path)
            logger.info("GEPRuntime: gene %s → %s written to %s",
                        old_asset_id, new_gene.asset_id, lib_path)
        except (OSError, json.JSONDecodeError) as e:
            logger.error("GEPRuntime: failed to write gene update: %s", e)

    # ---- Helpers ---------------------------------------------------------------

    def gene_stats(self, gene_asset_id: str) -> dict[str, Any]:
        """Return usage stats for a gene from event history."""
        events = self.event_store.load_for_gene(gene_asset_id)
        total = len(events)
        successes = sum(1 for e in events if e.outcome_status == "success")
        failures = sum(1 for e in events if e.outcome_status == "failed")
        avg_score = (
            sum(e.outcome_score for e in events) / total if total else 0.0
        )
        return {
            "asset_id": gene_asset_id,
            "total_uses": total,
            "successes": successes,
            "failures": failures,
            "success_rate": successes / total if total else 0.0,
            "avg_score": round(avg_score, 3),
        }

    def library_report(self) -> list[dict]:
        """Return stats for all registered genes."""
        return [self.gene_stats(g.asset_id) for _, g in self.registry._entries]
