import pytest

from mirca.critical_agent.frozen_skill_retriever import FrozenDiagnosticSkillRetriever
from mirca.critical_agent.skill_manager import Skill
from mirca.skills.embedding_service import (
    DeterministicHashingEmbeddingService,
    FAISSIndex,
    MockEmbeddingService,
)


def _skill(skill_id: str) -> Skill:
    return Skill(
        skill_id=skill_id,
        name=f"Diagnostic {skill_id}",
        version="1.0",
        applicable_error_types=["context_ignorance"],
        analysis_procedure=f"Inspect evidence for {skill_id}",
        tool_calls=["token_entropy"],
        success_criteria="Mechanism is supported by a measured MI signal.",
        trigger_keywords=[skill_id],
        gotchas=["Do not confuse symptoms with causes."],
    )


def test_frozen_retriever_returns_exactly_three_cosine_ranked_diagnostic_skills():
    skills = [_skill(f"skill_{index}") for index in range(4)]
    skills.append(_skill("skill_feedback_summary"))
    retriever = FrozenDiagnosticSkillRetriever(skills, MockEmbeddingService(dim=16))
    rows = retriever.retrieve("context error after an incorrect edit", top_k=3,min_similarity=None)
    assert len(rows) == 3
    assert all(row.skill.skill_id != "skill_feedback_summary" for row in rows)
    assert [row.cosine_similarity for row in rows] == sorted(
        (row.cosine_similarity for row in rows), reverse=True
    )
    assert retriever.format_for_ca(rows).count("Top-") == 3


def test_frozen_retriever_allows_one_validated_skill_and_fails_with_none():
    retriever = FrozenDiagnosticSkillRetriever(
        [_skill("skill_1")], MockEmbeddingService(dim=8)
    )
    rows = retriever.retrieve("context error", top_k=3,min_similarity=None)
    assert len(rows) == 1
    assert rows[0].skill.skill_id == "skill_1"

    with pytest.raises(ValueError, match="at least one"):
        FrozenDiagnosticSkillRetriever(
            [_skill("skill_feedback_summary")],
            MockEmbeddingService(dim=8),
        )


def test_frozen_retriever_normalizes_legacy_list_text_fields():
    skills = [_skill(f"skill_{index}") for index in range(3)]
    skills[0].description = ["Inspect the traceback.", "Verify the target module."]
    skills[0].analysis_procedure = ["Measure entropy.", "Compare attention."]
    skills[0].success_criteria = ["Localized", "Externally validated"]

    retriever = FrozenDiagnosticSkillRetriever(
        skills, DeterministicHashingEmbeddingService(dim=256)
    )
    rows = retriever.retrieve("traceback target module", top_k=3,min_similarity=None)
    rendered = retriever.format_for_ca(rows)

    assert len(rows) == 3
    assert "Inspect the traceback" in FrozenDiagnosticSkillRetriever._embedding_text(
        skills[0]
    )
    assert "Measure entropy" in rendered
    assert "Externally validated" in rendered


def test_external_faiss_sidecar_is_actual_indexflatip(monkeypatch):
    monkeypatch.setenv("MIRCA_FORCE_EXTERNAL_FAISS", "1")
    index = FAISSIndex(MockEmbeddingService(dim=16))
    index.build(["alpha", "beta", "gamma"])
    rows = index.search("alpha", top_k=3)
    assert index.backend == "external_faiss_indexflatip"
    assert len(rows) == 3
    assert rows[0][0] == 0
    assert rows[0][1] == pytest.approx(1.0)


def test_production_hashing_embeddings_are_normalized_and_reproducible():
    first = DeterministicHashingEmbeddingService(dim=256)
    second = DeterministicHashingEmbeddingService(dim=256)
    vector_a = first.encode("context ignorance in repository inspection")
    vector_b = second.encode("context ignorance in repository inspection")
    assert vector_a.shape == (1, 256)
    assert vector_a.tolist() == vector_b.tolist()
    assert sum(value * value for value in vector_a[0]) == pytest.approx(1.0)
