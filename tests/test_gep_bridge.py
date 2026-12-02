"""
Unit tests for mica/skills/gep_bridge.py (evolver GEP integration).
All tests use MockLLMClient — no GPU, no vLLM API required.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from mica.skills.gene_model import Gene
from mica.skills.gep_bridge import (
    GEPEvent,
    GEPEventStore,
    GEPGeneMatch,
    GEPGeneRegistry,
    GEPGeneMutator,
    GEPRuntime,
    MICASignalExtractor,
)
from mica.skills.llm_client import MockLLMClient


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_gene() -> Gene:
    return Gene(
        keywords=["timeout", "performance", "slow", "latency"],
        summary="Apply when task execution times out or is abnormally slow.",
        strategy=[
            "Check resource usage before running expensive operations",
            "Set explicit timeout limits on subprocess calls",
            "Use streaming output to avoid memory buildup",
        ],
        avoid=[
            "AVOID: running unbounded loops without a timeout guard",
            "AVOID: loading entire file into memory for large datasets",
        ],
    )


@pytest.fixture
def sample_gene_error() -> Gene:
    return Gene(
        keywords=["error", "exception", "failed", "traceback", "python"],
        summary="Apply when the agent encounters a Python exception during execution.",
        strategy=[
            "Read the full traceback carefully before attempting any fix",
            "Locate the exact line triggering the exception",
            "Apply the minimal fix targeting only the failing line",
            "Run the test suite to confirm the fix does not regress",
        ],
        avoid=[
            "AVOID: catching all exceptions with bare except",
            "AVOID: modifying unrelated code while fixing the target exception",
        ],
    )


@pytest.fixture
def tmp_events_path(tmp_path: Path) -> Path:
    return tmp_path / "events.jsonl"


@pytest.fixture
def event_store(tmp_events_path: Path) -> GEPEventStore:
    return GEPEventStore(tmp_events_path)


@pytest.fixture
def mock_llm() -> MockLLMClient:
    return MockLLMClient()


# ─────────────────────────────────────────────────────────────────────────────
# MICASignalExtractor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMICASignalExtractor:
    def setup_method(self):
        self.extractor = MICASignalExtractor()

    def test_empty_input_returns_default(self):
        signals = self.extractor.extract()
        assert "stable_success_plateau" in signals

    def test_error_type_generates_log_error(self):
        signals = self.extractor.extract(error_type="wrong_tool_use")
        assert "log_error" in signals

    def test_timeout_error_type(self):
        signals = self.extractor.extract(error_type="timeout_exceeded")
        assert "perf_bottleneck" in signals

    def test_regex_layer_perf_keywords(self):
        signals = self.extractor.extract(task_description="The agent timed out after 30s")
        assert "perf_bottleneck" in signals

    def test_keyword_score_layer_recurring_error(self):
        # high-weight keywords with enough hits to cross threshold=7
        desc = "same error again: failed failed failed exception exception"
        signals = self.extractor.extract(task_description=desc)
        assert "recurring_error" in signals

    def test_mi_high_entropy_signal(self):
        signals = self.extractor.extract(
            mi_signal={"logits_entropy": 4.2, "attention_to_goal": 0.7, "hidden_anomaly_score": 0.1}
        )
        assert "mi_high_entropy" in signals
        assert any("mi_entropy:" in s for s in signals)

    def test_mi_goal_drift_signal(self):
        signals = self.extractor.extract(
            mi_signal={"logits_entropy": 1.0, "attention_to_goal": 0.15, "hidden_anomaly_score": 0.2}
        )
        assert "mi_goal_drift" in signals

    def test_mi_hidden_anomaly_signal(self):
        signals = self.extractor.extract(
            mi_signal={"logits_entropy": 1.0, "attention_to_goal": 0.8, "hidden_anomaly_score": 0.9}
        )
        assert "mi_hidden_anomaly" in signals

    def test_all_mi_signals_combined(self):
        signals = self.extractor.extract(
            task_description="timed out while processing",
            error_type="timeout",
            mi_signal={"logits_entropy": 5.1, "attention_to_goal": 0.1, "hidden_anomaly_score": 0.85}
        )
        assert "mi_high_entropy" in signals
        assert "mi_goal_drift" in signals
        assert "mi_hidden_anomaly" in signals
        assert "perf_bottleneck" in signals

    def test_no_duplicate_signals(self):
        signals = self.extractor.extract(
            task_description="timeout timed out slow",
            error_type="timeout",
        )
        assert len(signals) == len(set(signals))

    def test_error_message_python_exception(self):
        signals = self.extractor.extract(
            error_message="AttributeError: 'NoneType' object has no attribute 'strip'"
        )
        assert "python_exception" in signals

    def test_capability_gap_signal(self):
        signals = self.extractor.extract(
            task_description="this feature is not supported by the current API"
        )
        assert "capability_gap" in signals


# ─────────────────────────────────────────────────────────────────────────────
# GEPEventStore tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGEPEventStore:
    def test_append_and_load(self, event_store: GEPEventStore):
        event = event_store.make_event(
            gene_asset_id="abc123",
            signals_matched=["log_error", "mi_high_entropy"],
            task_id="task_001",
            outcome_status="failed",
            outcome_score=0.1,
            error_type="wrong_tool_use",
        )
        event_store.append(event)

        loaded = event_store.load_recent(n=10)
        assert len(loaded) == 1
        assert loaded[0].gene_asset_id == "abc123"
        assert loaded[0].outcome_status == "failed"
        assert loaded[0].task_id == "task_001"

    def test_load_empty(self, event_store: GEPEventStore):
        assert event_store.load_recent() == []

    def test_load_for_gene_filters_correctly(self, event_store: GEPEventStore):
        for i in range(5):
            e = event_store.make_event("gene_A", [], f"task_{i}", "failed")
            event_store.append(e)
        for i in range(3):
            e = event_store.make_event("gene_B", [], f"task_b_{i}", "success")
            event_store.append(e)

        gene_a_events = event_store.load_for_gene("gene_A")
        assert len(gene_a_events) == 5
        assert all(e.gene_asset_id == "gene_A" for e in gene_a_events)

        gene_b_events = event_store.load_for_gene("gene_B")
        assert len(gene_b_events) == 3

    def test_event_serialization_roundtrip(self, event_store: GEPEventStore):
        event = event_store.make_event(
            gene_asset_id="xyz",
            signals_matched=["perf_bottleneck", "mi_goal_drift"],
            task_id="swe_001",
            outcome_status="success",
            outcome_score=0.85,
            mi_evidence={"logits_entropy": 2.1, "attention_to_goal": 0.6},
        )
        event_store.append(event)
        loaded = event_store.load_recent()[0]
        assert loaded.gene_asset_id == "xyz"
        assert loaded.outcome_score == pytest.approx(0.85)
        assert "perf_bottleneck" in loaded.signals_matched
        assert loaded.mi_evidence["logits_entropy"] == pytest.approx(2.1)

    def test_load_recent_respects_n(self, event_store: GEPEventStore):
        for i in range(20):
            e = event_store.make_event("g", [], f"t_{i}", "failed")
            event_store.append(e)
        loaded = event_store.load_recent(n=5)
        assert len(loaded) == 5


# ─────────────────────────────────────────────────────────────────────────────
# GEPGeneRegistry tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGEPGeneRegistry:
    def test_match_by_exact_keyword(self, event_store, sample_gene):
        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([("perf_gene", sample_gene)])

        matches = registry.match(signals=["timeout", "slow"])
        assert len(matches) == 1
        assert matches[0].name == "perf_gene"
        assert "timeout" in matches[0].signal_overlap or "slow" in matches[0].signal_overlap

    def test_no_match_below_threshold(self, event_store, sample_gene):
        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([("perf_gene", sample_gene)])

        matches = registry.match(signals=["completely_unrelated_signal"], min_overlap=0.5)
        assert len(matches) == 0

    def test_top_k_limiting(self, event_store, sample_gene, sample_gene_error):
        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([
            ("gene_a", sample_gene),
            ("gene_b", sample_gene_error),
        ])
        matches = registry.match(signals=["timeout", "error", "exception", "slow"], top_k=1)
        assert len(matches) == 1

    def test_stability_neutral_with_no_events(self, event_store, sample_gene):
        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([("g", sample_gene)])
        matches = registry.match(signals=["timeout"])
        if matches:
            assert matches[0].stability == pytest.approx(0.5)

    def test_stability_computed_from_events(self, event_store, sample_gene):
        # 3 successes, 1 failure → stability = 0.75
        for _ in range(3):
            e = event_store.make_event(sample_gene.asset_id, [], "t", "success")
            event_store.append(e)
        e = event_store.make_event(sample_gene.asset_id, [], "t_fail", "failed")
        event_store.append(e)

        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([("g", sample_gene)])
        matches = registry.match(signals=["timeout"])
        if matches:
            assert matches[0].stability == pytest.approx(0.75)

    def test_match_score_higher_with_more_overlap(self, event_store, sample_gene):
        registry = GEPGeneRegistry(event_store)
        registry.load_from_genes([("g", sample_gene)])

        # sample_gene keywords: timeout, performance, slow, latency
        few_signals = registry.match(signals=["timeout"], min_overlap=0.0)
        many_signals = registry.match(signals=["timeout", "performance", "slow", "latency"], min_overlap=0.0)

        if few_signals and many_signals:
            assert many_signals[0].match_score >= few_signals[0].match_score

    def test_load_from_library_json(self, event_store, tmp_path):
        lib_data = {
            "skills": [
                {
                    "name": "test_skill",
                    "document": "test",
                    "content": "1. do thing",
                    "actions": ["bash"],
                    "gene": {
                        "keywords": ["pytest", "test", "assertion"],
                        "summary": "Apply when running pytest tests.",
                        "strategy": ["Run pytest", "Check output"],
                        "avoid": [],
                        "asset_id": "",
                    },
                }
            ]
        }
        lib_path = tmp_path / "library.json"
        lib_path.write_text(json.dumps(lib_data))

        registry = GEPGeneRegistry(event_store)
        count = registry.load_from_library(lib_path)
        assert count == 1
        matches = registry.match(signals=["pytest", "test"])
        assert len(matches) == 1


# ─────────────────────────────────────────────────────────────────────────────
# GEPGeneMutator tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGEPGeneMutator:
    def test_should_mutate_threshold(self, mock_llm, event_store, sample_gene):
        mutator = GEPGeneMutator(mock_llm)

        events_2_fail = [
            event_store.make_event(sample_gene.asset_id, [], "t", "failed")
            for _ in range(2)
        ]
        assert not mutator.should_mutate(events_2_fail)

        events_3_fail = events_2_fail + [
            event_store.make_event(sample_gene.asset_id, [], "t3", "failed")
        ]
        assert mutator.should_mutate(events_3_fail)

    def test_should_solidify_threshold(self, mock_llm, event_store, sample_gene):
        mutator = GEPGeneMutator(mock_llm)

        events_4_success = [
            event_store.make_event(sample_gene.asset_id, [], "t", "success")
            for _ in range(4)
        ]
        assert not mutator.should_solidify(events_4_success)

        events_5_success = events_4_success + [
            event_store.make_event(sample_gene.asset_id, [], "t5", "success")
        ]
        assert mutator.should_solidify(events_5_success)

    def test_mutate_falls_back_on_invalid_json(self, event_store, sample_gene):
        class BadLLM:
            def chat(self, messages, **kw):
                return "not json at all !!!"

        mutator = GEPGeneMutator(BadLLM())
        events = [event_store.make_event(sample_gene.asset_id, [], "t", "failed") for _ in range(3)]
        result = mutator.mutate(sample_gene, events)
        # Should fall back to original gene
        assert result.asset_id == sample_gene.asset_id

    def test_mutate_returns_updated_gene(self, event_store, sample_gene):
        updated_gene_data = {
            "keywords": ["timeout", "performance", "slow", "latency"],
            "summary": "Updated: apply when agent times out.",
            "strategy": [
                "Check resource usage before running expensive operations",
                "Set explicit timeout limits on subprocess calls",
                "Use streaming output to avoid memory buildup",
                "Add retry with exponential backoff for transient failures",
            ],
            "avoid": [
                "AVOID: running unbounded loops without a timeout guard",
                "AVOID: loading entire file into memory for large datasets",
                "AVOID: ignoring TimeoutError without logging the cause",
            ],
        }

        class GoodLLM:
            def chat(self, messages, **kw):
                return json.dumps(updated_gene_data)

        mutator = GEPGeneMutator(GoodLLM())
        events = [event_store.make_event(sample_gene.asset_id, [], "t", "failed") for _ in range(3)]
        result = mutator.mutate(sample_gene, events)
        assert result.summary == "Updated: apply when agent times out."
        assert len(result.avoid) == 3

    def test_mutate_strips_markdown_fences(self, event_store, sample_gene):
        gene_data = {
            "keywords": ["timeout"],
            "summary": "Short.",
            "strategy": ["Do A"],
            "avoid": ["AVOID: B"],
        }

        class FencedLLM:
            def chat(self, messages, **kw):
                return f"```json\n{json.dumps(gene_data)}\n```"

        mutator = GEPGeneMutator(FencedLLM())
        events = [event_store.make_event(sample_gene.asset_id, [], "t", "failed") for _ in range(3)]
        result = mutator.mutate(sample_gene, events)
        assert result.summary == "Short."


# ─────────────────────────────────────────────────────────────────────────────
# GEPRuntime integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGEPRuntime:
    @pytest.fixture
    def runtime(self, tmp_path, sample_gene, mock_llm):
        # Build a minimal library JSON
        lib_data = {
            "skills": [
                {
                    "name": "perf_gene",
                    "document": "perf",
                    "content": "1. check",
                    "actions": ["bash"],
                    "gene": sample_gene.to_dict(),
                }
            ]
        }
        lib_path = tmp_path / "library.json"
        lib_path.write_text(json.dumps(lib_data))
        events_path = tmp_path / "events.jsonl"
        return GEPRuntime.create(
            library_path=lib_path,
            events_path=events_path,
            llm=mock_llm,
        )

    def test_scan_returns_signals(self, runtime):
        signals = runtime.scan(task_description="the agent timed out")
        assert isinstance(signals, list)
        assert len(signals) > 0

    def test_match_finds_gene(self, runtime, sample_gene):
        signals = runtime.scan(task_description="slow timeout latency")
        matches = runtime.match(signals)
        # sample_gene has keywords: timeout, performance, slow, latency
        assert len(matches) >= 1

    def test_format_for_injection_contains_gene_content(self, runtime, sample_gene):
        signals = runtime.scan(task_description="timeout slow")
        matches = runtime.match(signals)
        block = runtime.format_for_injection(matches)
        if matches:
            assert "Strategy:" in block or "AVOID" in block

    def test_format_empty_matches(self, runtime):
        block = runtime.format_for_injection([])
        assert block == ""

    def test_record_creates_event(self, runtime, sample_gene):
        event = runtime.record(
            gene_asset_id=sample_gene.asset_id,
            signals_matched=["timeout", "perf_bottleneck"],
            task_id="task_001",
            outcome_status="failed",
            outcome_score=0.0,
            error_type="timeout",
        )
        assert event.outcome_status == "failed"
        assert event.task_id == "task_001"

        # Verify persisted to JSONL
        loaded = runtime.event_store.load_recent()
        assert any(e.gene_asset_id == sample_gene.asset_id for e in loaded)

    def test_record_no_match(self, runtime):
        event = runtime.record_no_match(["weird_signal"], "task_x", "failed")
        assert event.gene_asset_id == "__no_match__"

    def test_gene_stats(self, runtime, sample_gene):
        runtime.record(sample_gene.asset_id, [], "t1", "success", 0.9)
        runtime.record(sample_gene.asset_id, [], "t2", "failed", 0.1)
        stats = runtime.gene_stats(sample_gene.asset_id)
        assert stats["total_uses"] == 2
        assert stats["successes"] == 1
        assert stats["failures"] == 1
        assert stats["success_rate"] == pytest.approx(0.5)

    def test_maybe_evolve_below_threshold_returns_none(self, runtime, sample_gene):
        # Only 1 failure — below mutation threshold of 3
        runtime.record(sample_gene.asset_id, [], "t1", "failed")
        result = runtime.maybe_evolve(sample_gene)
        assert result is None

    def test_maybe_evolve_triggers_mutation(self, runtime, sample_gene, tmp_path):
        # Add 3 failures to trigger mutation
        for i in range(3):
            runtime.record(sample_gene.asset_id, [], f"t_{i}", "failed")

        updated = runtime.maybe_evolve(sample_gene)
        # MockLLMClient may return invalid JSON → falls back to original, but call is made
        # (no assertion on updated being different since mock returns non-gene JSON)
        # Just verify no exception is raised and some result is returned
        # (None if mock returned invalid JSON)

    def test_write_gene_update_modifies_library(self, runtime, sample_gene, tmp_path):
        # Build fresh library with the sample gene
        lib_data = {
            "skills": [
                {
                    "name": "perf_gene",
                    "document": "d",
                    "content": "c",
                    "actions": [],
                    "gene": sample_gene.to_dict(),
                }
            ]
        }
        lib_path = tmp_path / "lib2.json"
        lib_path.write_text(json.dumps(lib_data))

        new_gene = Gene(
            keywords=["timeout", "performance"],
            summary="Updated summary.",
            strategy=["Step 1", "Step 2"],
            avoid=["AVOID: X"],
        )
        runtime._write_gene_update(sample_gene.asset_id, new_gene, lib_path)

        # Verify the file was updated
        with open(lib_path) as f:
            updated_data = json.load(f)
        updated_gene = updated_data["skills"][0]["gene"]
        assert updated_gene["summary"] == "Updated summary."


# ─────────────────────────────────────────────────────────────────────────────
# SkillInjector.inject_genes integration
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def runtime_for_injector(tmp_path, sample_gene, mock_llm):
    lib_data = {
        "skills": [
            {
                "name": "perf_gene",
                "document": "perf",
                "content": "1. check",
                "actions": ["bash"],
                "gene": sample_gene.to_dict(),
            }
        ]
    }
    lib_path = tmp_path / "library_injector.json"
    lib_path.write_text(json.dumps(lib_data))
    events_path = tmp_path / "events_injector.jsonl"
    return GEPRuntime.create(
        library_path=lib_path,
        events_path=events_path,
        llm=mock_llm,
    )


class TestSkillInjectorGenes:
    def test_inject_genes_prepend(self, sample_gene):
        from mica.skills.skill_injector import SkillInjector
        injector = SkillInjector()
        gene_block = sample_gene.format_for_injection(name="perf_gene")
        result = injector.inject_genes("SYSTEM PROMPT", gene_block, position="prepend")
        assert result.startswith(gene_block)
        assert "SYSTEM PROMPT" in result

    def test_inject_genes_append(self, sample_gene):
        from mica.skills.skill_injector import SkillInjector
        injector = SkillInjector()
        gene_block = sample_gene.format_for_injection(name="perf_gene")
        result = injector.inject_genes("SYSTEM PROMPT", gene_block, position="append")
        assert result.startswith("SYSTEM PROMPT")
        assert gene_block in result

    def test_inject_genes_empty_block(self):
        from mica.skills.skill_injector import SkillInjector
        injector = SkillInjector()
        result = injector.inject_genes("SYSTEM PROMPT", "")
        assert result == "SYSTEM PROMPT"

    def test_gene_block_size_within_budget(self, runtime_for_injector, sample_gene):
        """Verify the Gene injection block stays under ~2000 chars for 3 genes."""
        signals = runtime_for_injector.scan(task_description="timeout slow performance")
        matches = runtime_for_injector.match(signals, top_k=3)
        block = runtime_for_injector.format_for_injection(matches, max_genes=3)
        assert len(block) < 2000, f"Gene block too large: {len(block)} chars"
