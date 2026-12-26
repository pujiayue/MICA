"""Pure FAISS-cosine retrieval over frozen Critical-Agent diagnostic skills."""

from __future__ import annotations

from dataclasses import dataclass
import re
from .skill_policy import MAIN_CUTOFF, K_GRID
from typing import Sequence

from mirca.critical_agent.skill_manager import Skill
from mirca.skills.embedding_service import FAISSIndex


@dataclass(frozen=True)
class RetrievedDiagnosticSkill:
    skill: Skill
    cosine_similarity: float
    entity_types: tuple[str, ...] = ()


class FrozenDiagnosticSkillRetriever:
    """Build one immutable normalized-inner-product index for held-out inference.

    Unlike the historical CodingSkill retriever, this class does not add keyword,
    repository or success-rate boosts.  With normalized embeddings and
    ``faiss.IndexFlatIP``, the returned score is exactly cosine similarity.
    """

    def __init__(self, skills: Sequence[Skill], embed_service) -> None:
        self._skills = sorted(
            (skill for skill in skills if skill.skill_id != "skill_feedback_summary"),
            key=lambda skill: skill.skill_id,
        )
        if not self._skills:
            raise ValueError(
                "formal FAISS retrieval requires at least one frozen diagnostic skill; "
                f"got {len(self._skills)}"
            )
        self._index = FAISSIndex(embed_service)
        self._index.build([self._embedding_text(skill) for skill in self._skills])

    @staticmethod
    def _as_text(value: object) -> str:
        """Normalize legacy scalar/list skill fields without changing content."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value if item is not None)
        return str(value)

    @staticmethod
    def _embedding_text(skill: Skill) -> str:
        return "\n".join(
            part for part in (
                FrozenDiagnosticSkillRetriever._as_text(skill.name),
                "Applicable scenarios: " + ", ".join(
                    FrozenDiagnosticSkillRetriever._as_text(item)
                    for item in skill.applicable_error_types
                ),
                FrozenDiagnosticSkillRetriever._as_text(skill.description),
                FrozenDiagnosticSkillRetriever._as_text(skill.analysis_procedure),
                "Triggers: " + ", ".join(
                    FrozenDiagnosticSkillRetriever._as_text(item)
                    for item in skill.trigger_keywords
                ),
                "Gotchas: " + "; ".join(
                    FrozenDiagnosticSkillRetriever._as_text(item)
                    for item in skill.gotchas
                ),
            )
            if part
        )

    @staticmethod
    def infer_entity_types(text: str) -> set[str]:
        """Coarse but auditable entity typing used to reject name-only matches."""
        lowered = text.lower()
        types: set[str] = set()
        if re.search(r"(?:^|[\s`])[^\s`/]+\.py\b|\b(?:file|repo|module|class|method|api)\b", lowered):
            types.add("software_entity")
        if re.search(r"\b(?:nddata|dataframe|ndarray|record array|table column)\b", lowered):
            types.add("data_api")
        if re.search(r"\b(?:attention mask|hidden state|logits|transformer|token attention)\b", lowered):
            types.add("model_internal")
        if re.search(r"\b(?:dependency|package|import|runtime|environment)\b", lowered):
            types.add("dependency_environment")
        if re.search(r"\b(?:pytest|test failure|assertion|regression test)\b", lowered):
            types.add("test_entity")
        return types

    @staticmethod
    def _entity_types_compatible(query_types: set[str], skill_types: set[str]) -> bool:
        # A data-library `.mask` and a transformer attention mask are the key
        # forbidden homonym. Other categories may co-exist in a software issue.
        if "data_api" in query_types and "model_internal" in skill_types \
                and "model_internal" not in query_types:
            return False
        if "model_internal" in query_types and "data_api" in skill_types \
                and "data_api" not in query_types:
            return False
        return True

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_similarity: float | None = MAIN_CUTOFF,
        enforce_entity_types: bool = False,
    ) -> list[RetrievedDiagnosticSkill]:
        if top_k not in K_GRID:
            raise ValueError("unsupported diagnostic retrieval depth")
        found = self._index.search(query, top_k=len(self._skills))
        return self._filter(query, found, top_k, min_similarity, enforce_entity_types)

    def retrieve_case(self, query: str, *, top_k: int, min_similarity: float):
        """Appendix D only. Use the full frozen query to check entity compatibility."""
        from mirca.evaluation.source_ablation import query_views
        from .skill_policy import DEFAULT_K

        if top_k != DEFAULT_K:
            raise ValueError("Appendix D uses the default retrieval depth")
        by_skill = {i: [] for i in range(len(self._skills))}
        for view in query_views(query):
            for i, score in self._index.search(view, top_k=len(self._skills)):
                if not -1.000001 <= float(score) <= 1.000001:
                    raise ValueError("invalid view cosine similarity")
                by_skill[i].append(float(score))
        if any(len(scores) != 3 for scores in by_skill.values()):
            raise ValueError("incomplete case-study retrieval")
        ranked = sorted(((i, max(scores)) for i, scores in by_skill.items()),
                        key=lambda row: (-row[1], self._skills[row[0]].skill_id))
        matches = self._filter(query, ranked, top_k, min_similarity, True)
        scores = {self._skills[i].skill_id: values for i, values in by_skill.items()}
        return matches, scores

    def _filter(self, query, found, top_k, min_similarity, enforce_entity_types):
        query_types = self.infer_entity_types(query)
        rows: list[RetrievedDiagnosticSkill] = []
        for index, score in found:
            skill = self._skills[index]
            skill_types = self.infer_entity_types(self._embedding_text(skill))
            if not -1.000001 <= float(score) <= 1.000001:
                raise ValueError("invalid cosine similarity")
            if min_similarity is not None and score < min_similarity:
                continue
            if enforce_entity_types and not self._entity_types_compatible(
                query_types, skill_types
            ):
                continue
            rows.append(RetrievedDiagnosticSkill(
                skill, score, tuple(sorted(skill_types))
            ))
            if len(rows) == top_k:
                break
        return rows

    @property
    def faiss_backend(self) -> str:
        return self._index.backend

    @property
    def embedding_backend(self) -> str:
        return self._index.embedding_backend

    @staticmethod
    def format_for_ca(rows: Sequence[RetrievedDiagnosticSkill]) -> str:
        blocks: list[str] = []
        for rank, row in enumerate(rows, 1):
            skill = row.skill
            blocks.append(
                f"Top-{rank} skill [{skill.skill_id}] "
                f"{FrozenDiagnosticSkillRetriever._as_text(skill.name)} "
                f"(cosine={row.cosine_similarity:.6f})\n"
                "Applicable scenarios: "
                f"{', '.join(FrozenDiagnosticSkillRetriever._as_text(item) for item in skill.applicable_error_types)}\n"
                "Analysis procedure: "
                f"{FrozenDiagnosticSkillRetriever._as_text(skill.analysis_procedure)}\n"
                "Success criteria: "
                f"{FrozenDiagnosticSkillRetriever._as_text(skill.success_criteria)}\n"
                "Gotchas: "
                f"{'; '.join(FrozenDiagnosticSkillRetriever._as_text(item) for item in skill.gotchas)}"
            )
        return "\n\n".join(blocks)
