"""Tests for MIKnowledgeBase and KB tool integration.

Tests:
- Progressive disclosure: search() does NOT expose method content
- add_paper() then search() finds it
- get_abstract(), get_method(), get_script()
- list_topics()
- keyword fallback search accuracy (top-5 coverage ≥ 80%)
- KB tools registered into ProbeToolRegistry
"""

import json
import pytest
from pathlib import Path

from mica.critical_agent.knowledge_base import MIKnowledgeBase, PaperSummary


@pytest.fixture
def tmp_kb(tmp_path: Path) -> MIKnowledgeBase:
    """Empty knowledge base in a temp directory."""
    return MIKnowledgeBase(root_dir=str(tmp_path / "kb"))


@pytest.fixture
def populated_kb(tmp_path: Path) -> MIKnowledgeBase:
    """KB pre-populated with 7 papers across multiple topics."""
    kb = MIKnowledgeBase(root_dir=str(tmp_path / "kb"))
    PAPERS = [
        {
            "paper_id": "attn_001",
            "title": "Attention Is All You Need",
            "venue": "NeurIPS",
            "year": 2017,
            "abstract": "We propose the Transformer, based solely on attention mechanisms, "
                        "dispensing with recurrence and convolutions entirely.",
            "topic_tags": ["attention"],
            "method": "Multi-head attention with queries, keys, and values...",
        },
        {
            "paper_id": "induction_001",
            "title": "In-context Learning and Induction Heads",
            "venue": "ICLR",
            "year": 2022,
            "abstract": "We study the mechanism of in-context learning and identify induction "
                        "heads as key components responsible for sequence completion in transformers.",
            "topic_tags": ["attention", "induction_heads", "circuits"],
            "method": "We analyze attention patterns and identify two-layer induction circuits...",
        },
        {
            "paper_id": "probe_001",
            "title": "Probing Classifiers for Language Model Representations",
            "venue": "EMNLP",
            "year": 2022,
            "abstract": "Linear probing classifiers reveal what syntactic and semantic information "
                        "is encoded in hidden states of language models.",
            "topic_tags": ["hidden_states"],
            "method": "We train linear probes on layer activations to predict linguistic properties...",
        },
        {
            "paper_id": "logit_001",
            "title": "Interpreting GPT via Logit Lens",
            "venue": "ICLR",
            "year": 2023,
            "abstract": "The logit lens technique allows visualizing how transformer models "
                        "progressively refine next-token predictions across layers.",
            "topic_tags": ["logits"],
            "method": "We apply unembedding matrix to intermediate hidden states to obtain logit distributions...",
        },
        {
            "paper_id": "sae_001",
            "title": "Towards Monosemanticity via Sparse Autoencoders",
            "venue": "ICLR",
            "year": 2024,
            "abstract": "Sparse autoencoders learn to decompose polysemantic neurons into "
                        "monosemantic features, addressing superposition in neural networks.",
            "topic_tags": ["sparse_autoencoders"],
            "method": "We train a sparse autoencoder with L1 penalty on MLP activations...",
            "script": "import torch\n# Apply SAE to hidden states\n",
        },
        {
            "paper_id": "steer_001",
            "title": "Representation Engineering: A Top-Down Approach",
            "venue": "NeurIPS",
            "year": 2023,
            "abstract": "Representation engineering identifies concept vectors in hidden states "
                        "for activation steering and behavior control of language models.",
            "topic_tags": ["activation_steering", "hidden_states"],
            "method": "We derive concept vectors via PCA on contrasting stimuli...",
        },
        {
            "paper_id": "agent_001",
            "title": "Failure Analysis of LLM-Based Agents",
            "venue": "ICLR",
            "year": 2024,
            "abstract": "We systematically analyze failure modes of LLM agents in tool-use tasks, "
                        "identifying wrong tool calls, missing context, and hallucination as key error types.",
            "topic_tags": ["agent_failure"],
            "method": "We annotate 500 agent trajectories and build an error taxonomy...",
        },
    ]
    for p in PAPERS:
        kb.add_paper(
            paper_id=p["paper_id"],
            title=p["title"],
            venue=p["venue"],
            year=p["year"],
            abstract=p["abstract"],
            topic_tags=p["topic_tags"],
            method=p.get("method", ""),
            script=p.get("script"),
        )
    return kb


# ── Basic loading ─────────────────────────────────────────────────────────────

class TestLoad:
    def test_empty_kb_returns_no_papers(self, tmp_kb):
        assert tmp_kb.all_papers() == []

    def test_add_paper_persists(self, tmp_kb, tmp_path):
        tmp_kb.add_paper("p1", "Test Paper", "ICLR", 2024,
                         abstract="An abstract.", topic_tags=["attention"])
        kb2 = MIKnowledgeBase(root_dir=str(tmp_path / "kb"))
        assert len(kb2.all_papers()) == 1
        assert kb2.all_papers()[0].paper_id == "p1"

    def test_populated_kb_loads_all_papers(self, populated_kb):
        assert len(populated_kb.all_papers()) == 7

    def test_paper_metadata_correct(self, populated_kb):
        paper = populated_kb.get_paper("attn_001")
        assert paper is not None
        assert paper.title == "Attention Is All You Need"
        assert paper.venue == "NeurIPS"
        assert paper.year == 2017
        assert "attention" in paper.topic_tags

    def test_has_method_flag(self, populated_kb):
        paper = populated_kb.get_paper("attn_001")
        assert paper.has_method is True

    def test_has_script_flag_true(self, populated_kb):
        assert populated_kb.get_paper("sae_001").has_script is True

    def test_has_script_flag_false(self, populated_kb):
        assert populated_kb.get_paper("attn_001").has_script is False

    def test_meta_json_structure(self, tmp_kb, tmp_path):
        tmp_kb.add_paper("p2", "My Paper", "NeurIPS", 2023,
                         abstract="content", topic_tags=["circuits"], url="http://x.com")
        meta_file = tmp_path / "kb" / "papers" / "neurips_2023" / "p2" / "meta.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text())
        assert meta["paper_id"] == "p2"
        assert meta["venue"] == "NeurIPS"
        assert meta["year"] == 2023
        assert "has_script" in meta


# ── Progressive disclosure ─────────────────────────────────────────────────────

class TestProgressiveDisclosure:
    def test_search_does_not_return_method_content(self, populated_kb):
        """search() must NEVER leak level-2 method content in snippets."""
        results = populated_kb.search("attention induction heads", top_k=5)
        for r in results:
            assert "two-layer induction circuits" not in r.abstract_snippet
            assert "PCA on contrasting stimuli" not in r.abstract_snippet
            assert "L1 penalty on MLP" not in r.abstract_snippet

    def test_search_returns_paper_summaries(self, populated_kb):
        results = populated_kb.search("attention", top_k=3)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, PaperSummary)

    def test_abstract_snippet_length(self, populated_kb):
        for paper in populated_kb.all_papers():
            assert len(paper.abstract_snippet) <= 210  # 200 chars + small buffer

    def test_get_abstract_returns_title(self, populated_kb):
        abstract = populated_kb.get_abstract("attn_001")
        assert "Attention Is All You Need" in abstract

    def test_get_abstract_contains_abstract_text(self, populated_kb):
        abstract = populated_kb.get_abstract("attn_001")
        assert "attention mechanisms" in abstract.lower()

    def test_get_method_returns_level2_content(self, populated_kb):
        method = populated_kb.get_method("induction_001")
        assert "two-layer induction circuits" in method

    def test_get_method_not_in_search_snippet(self, populated_kb):
        method_text = populated_kb.get_method("sae_001")
        paper = populated_kb.get_paper("sae_001")
        assert "L1 penalty" not in paper.abstract_snippet

    def test_get_script_returns_level3(self, populated_kb):
        script = populated_kb.get_script("sae_001")
        assert script is not None
        assert "torch" in script or "SAE" in script or "hidden" in script.lower()

    def test_get_script_none_when_absent(self, populated_kb):
        assert populated_kb.get_script("attn_001") is None

    def test_get_abstract_missing_paper(self, populated_kb):
        assert "not found" in populated_kb.get_abstract("nonexistent_id")

    def test_get_method_missing_paper(self, populated_kb):
        assert "not found" in populated_kb.get_method("nonexistent_id")

    def test_get_script_missing_paper(self, populated_kb):
        assert populated_kb.get_script("nonexistent_id") is None


# ── Search accuracy ───────────────────────────────────────────────────────────

class TestSearch:
    def test_list_topics_contains_all_tags(self, populated_kb):
        topics = populated_kb.list_topics()
        expected = {"attention", "induction_heads", "circuits", "hidden_states",
                    "logits", "sparse_autoencoders", "activation_steering", "agent_failure"}
        assert expected.issubset(set(topics))

    def test_list_topics_sorted(self, populated_kb):
        topics = populated_kb.list_topics()
        assert topics == sorted(topics)

    def test_keyword_search_attention(self, populated_kb):
        results = populated_kb.search("attention head induction", top_k=5)
        tags_in_results = {tag for r in results for tag in r.topic_tags}
        assert "attention" in tags_in_results

    def test_keyword_search_agent_failure(self, populated_kb):
        results = populated_kb.search("LLM agent failure error tool call", top_k=5)
        assert "agent_001" in [r.paper_id for r in results]

    def test_keyword_search_sparse_autoencoders(self, populated_kb):
        results = populated_kb.search("sparse autoencoder monosemanticity features", top_k=5)
        assert "sae_001" in [r.paper_id for r in results]

    def test_keyword_search_top5_coverage(self, populated_kb):
        """For each topic query, at least 6/7 (≥80%) should surface the right paper."""
        queries = [
            ("attention patterns transformers", "attention"),
            ("induction heads in-context learning", "induction_heads"),
            ("linear probing language model hidden", "hidden_states"),
            ("logit lens token prediction", "logits"),
            ("sparse autoencoder superposition", "sparse_autoencoders"),
            ("representation engineering concept vector", "activation_steering"),
            ("LLM agent failure error localization", "agent_failure"),
        ]
        hits = 0
        for query, expected_tag in queries:
            results = populated_kb.search(query, top_k=5)
            if any(expected_tag in r.topic_tags for r in results):
                hits += 1
        coverage = hits / len(queries)
        assert coverage >= 0.8, (
            f"Top-5 coverage {coverage:.0%} < 80% ({hits}/{len(queries)} queries hit)"
        )

    def test_search_empty_kb(self, tmp_kb):
        assert tmp_kb.search("anything") == []

    def test_search_top_k_limit(self, populated_kb):
        results = populated_kb.search("attention", top_k=2)
        assert len(results) <= 2

    def test_search_top_k_larger_than_corpus(self, populated_kb):
        results = populated_kb.search("anything", top_k=100)
        assert len(results) <= 7


# ── Tool definitions ──────────────────────────────────────────────────────────

class TestToolDefinitions:
    def test_tool_definitions_count(self, populated_kb):
        assert len(populated_kb.get_tool_definitions()) == 3

    def test_tool_names(self, populated_kb):
        names = {t["function"]["name"] for t in populated_kb.get_tool_definitions()}
        assert names == {"search_papers", "get_paper_method", "get_paper_script"}

    def test_tool_defs_have_required_fields(self, populated_kb):
        for tool in populated_kb.get_tool_definitions():
            assert "type" in tool
            assert "function" in tool
            assert "name" in tool["function"]
            assert "description" in tool["function"]
            assert "parameters" in tool["function"]

    def test_dispatch_search_returns_snippets_not_method(self, populated_kb):
        result = populated_kb.dispatch_tool_call("search_papers", {"query": "attention", "top_k": 3})
        assert isinstance(result, list)
        for item in result:
            assert "paper_id" in item
            assert "title" in item
            assert "abstract_snippet" in item
            # Method content must not leak
            assert "two-layer induction circuits" not in str(item)
            assert "L1 penalty" not in str(item)

    def test_dispatch_search_snippet_length(self, populated_kb):
        result = populated_kb.dispatch_tool_call("search_papers", {"query": "attention", "top_k": 5})
        for item in result:
            assert len(item["abstract_snippet"]) <= 210

    def test_dispatch_get_paper_method(self, populated_kb):
        result = populated_kb.dispatch_tool_call("get_paper_method", {"paper_id": "induction_001"})
        assert "two-layer induction circuits" in result

    def test_dispatch_get_paper_script_present(self, populated_kb):
        result = populated_kb.dispatch_tool_call("get_paper_script", {"paper_id": "sae_001"})
        assert "[no script available" not in result

    def test_dispatch_get_paper_script_absent(self, populated_kb):
        result = populated_kb.dispatch_tool_call("get_paper_script", {"paper_id": "attn_001"})
        assert "[no script available" in result

    def test_dispatch_unknown_tool_raises(self, populated_kb):
        with pytest.raises(ValueError):
            populated_kb.dispatch_tool_call("nonexistent_tool", {})


# ── ProbeToolRegistry integration ─────────────────────────────────────────────

class TestKBToolRegistryIntegration:
    def test_register_kb_tools_adds_three_tools(self, tmp_path):
        from mica.probes.base_probe import ProbeToolRegistry
        from mica.critical_agent.kb_tools import register_kb_tools

        registry = ProbeToolRegistry()
        register_kb_tools(registry, kb_root=str(tmp_path / "kb"))

        names = {d["function"]["name"] for d in registry.get_tool_definitions()}
        assert {"search_papers", "get_paper_method", "get_paper_script"}.issubset(names)

    def test_kb_tool_call_via_registry(self, tmp_path):
        from mica.probes.base_probe import ProbeToolRegistry
        from mica.critical_agent.kb_tools import register_kb_tools

        registry = ProbeToolRegistry()
        kb = register_kb_tools(registry, kb_root=str(tmp_path / "kb"))
        kb.add_paper("p1", "Attention Paper", "ICLR", 2024,
                     abstract="Attention mechanisms drive language models.",
                     topic_tags=["attention"])

        result = registry.call("search_papers", step_id="s0",
                               trajectory_path="", query="attention", top_k=3)
        assert result.success
        papers = result.metrics["result"]
        assert any(p["paper_id"] == "p1" for p in papers)

    def test_kb_method_tool_via_registry(self, tmp_path):
        from mica.probes.base_probe import ProbeToolRegistry
        from mica.critical_agent.kb_tools import register_kb_tools

        registry = ProbeToolRegistry()
        kb = register_kb_tools(registry, kb_root=str(tmp_path / "kb"))
        kb.add_paper("p2", "Circuit Paper", "NeurIPS", 2023,
                     abstract="Circuits in transformers.",
                     topic_tags=["circuits"],
                     method="The full method uses activation patching...")

        result = registry.call("get_paper_method", step_id="s0",
                               trajectory_path="", paper_id="p2")
        assert result.success
        assert "activation patching" in result.metrics["result"]
