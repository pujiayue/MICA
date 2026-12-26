"""
FAISS-based skill retriever with keyword boost and repo-aware scoring.

Retrieval score = cosine_similarity + keyword_boost + repo_boost + success_boost
  keyword_boost : overlap between skill gene keywords and task text  (max +0.20)
  repo_boost    : skill.source_repo matches detected repo in query   (+0.10)
  success_boost : historical success_rate × 0.10                     (max +0.10)

Adapted from SkillX inference/retriever.py.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal, Optional

from .embedding_service import EmbeddingService, FAISSIndex, MockEmbeddingService
from .skill_model import CodingSkill, SkillLibrary, infer_repo_from_query

logger = logging.getLogger(__name__)

ConfidenceTier = Literal["high", "low"]

# Coefficient constants for the score composites
_KEYWORD_BOOST_PER_MATCH = 0.06
_KEYWORD_BOOST_MAX = 0.20
_REPO_BOOST = 0.10
_SUCCESS_BOOST_SCALE = 0.10  # success_rate × scale


@dataclass
class ScoredSkill:
    """A CodingSkill paired with its composite retrieval score and confidence tier."""
    skill: CodingSkill
    score: float          # composite score (cosine + boosts)
    cosine_score: float   # raw cosine similarity
    tier: ConfidenceTier


def _keyword_boost(skill: CodingSkill, query_lower: str) -> float:
    """Compute keyword match bonus between skill gene keywords and query text.

    For multi-word keywords (e.g. "data type"), splits into tokens and checks
    if any token appears in the query.  Single-word keywords use direct substring.
    Also checks skill name tokens as fallback when no gene is present.
    """
    keywords: list[str] = []
    if skill.gene is not None:
        keywords = skill.gene.keywords
    if not keywords:
        # fall back to name tokens
        keywords = re.split(r"[_\s]+", skill.name.lower())

    matches = 0
    for kw in keywords:
        kw_lower = kw.lower()
        if kw_lower in query_lower:
            matches += 1
        else:
            # try word-level match for multi-word or compound keywords
            tokens = re.split(r"[\s_-]+", kw_lower)
            if any(t and len(t) >= 4 and t in query_lower for t in tokens):
                matches += 1

    return min(matches * _KEYWORD_BOOST_PER_MATCH, _KEYWORD_BOOST_MAX)


def _repo_boost(skill: CodingSkill, query_repo: str) -> float:
    """Return repo-match bonus if skill and query are from the same repo."""
    if not query_repo:
        return 0.0
    skill_repo = skill.source_repo
    if skill_repo and skill_repo.lower() == query_repo.lower():
        return _REPO_BOOST
    return 0.0


def _success_boost(skill: CodingSkill) -> float:
    """Return historical success rate bonus (capped)."""
    return skill.success_rate * _SUCCESS_BOOST_SCALE


def _composite_score(skill: CodingSkill, cosine: float, query_lower: str, query_repo: str) -> float:
    """Combine cosine similarity with all boosts."""
    boost = (
        _keyword_boost(skill, query_lower)
        + _repo_boost(skill, query_repo)
        + _success_boost(skill)
    )
    return cosine + boost


class SkillRetriever:
    """
    Encodes CodingSkills into a FAISS flat index and retrieves top-k by
    composite score (cosine + keyword + repo + success boosts).

    The index is rebuilt whenever load_library() is called.
    """

    def __init__(
        self,
        embed_service: EmbeddingService | MockEmbeddingService,
        similarity_threshold: float = 0.30,
        dynamic_threshold_high: float = 0.30,
        dynamic_threshold_low: float = 0.20,  # raised from 0.15 to reduce noise
    ):
        self._embed = embed_service
        self.similarity_threshold = similarity_threshold
        self.dynamic_threshold_high = dynamic_threshold_high
        self.dynamic_threshold_low = dynamic_threshold_low
        self._index: Optional[FAISSIndex] = None
        self._skills: list[CodingSkill] = []

    def load_library(self, library: SkillLibrary) -> None:
        """Build FAISS index from library. Must be called before retrieve()."""
        self._skills = library.get_all()
        if not self._skills:
            self._index = None
            logger.warning("SkillRetriever: empty library — index not built")
            return
        self._index = FAISSIndex(self._embed)
        texts = [s.get_embedding_text() for s in self._skills]
        self._index.build(texts)
        logger.info("SkillRetriever: index built with %d skills", len(self._skills))

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        threshold: Optional[float] = None,
    ) -> list[CodingSkill]:
        """Return up to top_k skills whose composite score exceeds threshold."""
        if self._index is None or not self._skills:
            return []
        threshold = threshold if threshold is not None else self.similarity_threshold
        scored = self.retrieve_with_scores(query, top_k=top_k, min_score=threshold)
        return [s.skill for s in scored]

    def retrieve_for_task(
        self,
        task_description: str,
        top_k: int = 3,
    ) -> list[CodingSkill]:
        return self.retrieve(task_description[:800], top_k=top_k)

    # ------------------------------------------------------------------
    # Scored retrieval (with composite scoring)
    # ------------------------------------------------------------------

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> list[ScoredSkill]:
        """Return up to top_k skills sorted by composite score.

        Composite = cosine + keyword_boost + repo_boost + success_boost.
        Skills with composite_score < min_score are excluded.
        """
        if self._index is None or not self._skills:
            return []

        # Retrieve more candidates than top_k from FAISS so boosts can re-rank
        faiss_k = min(len(self._skills), max(top_k * 3, 10))
        hits = self._index.search(query, top_k=faiss_k)

        query_lower = query.lower()
        query_repo = infer_repo_from_query(query)
        if query_repo:
            logger.debug("SkillRetriever: detected repo='%s' from query", query_repo)

        results: list[ScoredSkill] = []
        for idx, cosine in hits:
            if 0 <= idx < len(self._skills):
                skill = self._skills[idx]
                composite = _composite_score(skill, cosine, query_lower, query_repo)
                if composite >= min_score:
                    results.append(ScoredSkill(
                        skill=skill,
                        score=composite,
                        cosine_score=cosine,
                        tier="high" if composite >= self.dynamic_threshold_high else "low",
                    ))

        # Sort by composite score descending
        results.sort(key=lambda s: -s.score)

        # Trim to top_k after re-ranking
        return results[:top_k]

    def retrieve_dynamic(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[ScoredSkill]:
        """Per-task dynamic threshold retrieval with composite scoring.

        Strategy:
          1. Gather candidates with composite_score >= dynamic_threshold_low.
          2. If any candidate reaches dynamic_threshold_high → keep only those.
          3. Otherwise inject the best single candidate as a low-confidence hint.
          4. Return empty if nothing clears the low threshold.
        """
        candidates = self.retrieve_with_scores(
            query, top_k=top_k, min_score=self.dynamic_threshold_low
        )
        if not candidates:
            logger.debug("Dynamic retrieval: no candidates above low threshold %.2f",
                         self.dynamic_threshold_low)
            return []

        high_tier = [c for c in candidates if c.tier == "high"]
        if high_tier:
            logger.debug("Dynamic retrieval: %d high-confidence skills (composite>=%.2f)",
                         len(high_tier), self.dynamic_threshold_high)
            return high_tier

        best = candidates[0]
        logger.debug(
            "Dynamic retrieval: no high-confidence match; injecting top-1 hint "
            "'%s' (composite=%.3f, cosine=%.3f)",
            best.skill.name, best.score, best.cosine_score,
        )
        return [best]

    def retrieve_dynamic_for_task(
        self,
        task_description: str,
        top_k: int = 3,
    ) -> list[ScoredSkill]:
        return self.retrieve_dynamic(task_description[:800], top_k=top_k)
