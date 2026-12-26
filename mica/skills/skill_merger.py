"""
Cluster similar skills with DBSCAN and merge each cluster via LLM.
Adapted from SkillX clustering/dbscan.py + clustering/merger.py.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from .embedding_service import EmbeddingService, MockEmbeddingService
from .llm_client import LLMClient, MockLLMClient
from .skill_model import CodingSkill, SkillMetadata

logger = logging.getLogger(__name__)

_MERGE_SYSTEM = """\
You are merging a group of similar coding skills into one canonical skill.
The merged skill should be MORE GENERAL than any individual skill in the group.

Output a single JSON object with keys:
  "name"     : concise snake_case name
  "document" : when/why to apply (2-4 sentences)
  "content"  : numbered step-by-step procedure
  "actions"  : combined list of action types
"""

_MERGE_PROMPT = """\
Merge the following {n} similar skills into one canonical skill:

{skills_text}

Output a single JSON object only.
"""


def _format_skills_for_merge(skills: list[CodingSkill]) -> str:
    parts = []
    for i, s in enumerate(skills, 1):
        parts.append(
            f"Skill {i} — {s.name}\n"
            f"  When: {s.document}\n"
            f"  Steps: {s.content[:400]}"
        )
    return "\n\n".join(parts)


class SkillMerger:
    """
    1. Embed all skills.
    2. DBSCAN cluster by cosine similarity.
    3. For each cluster with >1 member: LLM merge.
    4. Singletons pass through unchanged.
    """

    def __init__(
        self,
        embed_service: EmbeddingService | MockEmbeddingService,
        llm: LLMClient | MockLLMClient,
        eps: float = 0.15,          # DBSCAN eps in cosine distance space (1 - sim)
        min_samples: int = 1,
    ):
        self.embed = embed_service
        self.llm = llm
        self.eps = eps
        self.min_samples = min_samples

    def _cluster(self, skills: list[CodingSkill]) -> dict[int, list[int]]:
        """Return {cluster_id: [skill_indices]}. cluster_id=-1 are noise."""
        texts = [s.get_embedding_text() for s in skills]
        vecs = self.embed.encode(texts)
        # convert to cosine distance
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        vecs_norm = vecs / norms
        dist = 1 - (vecs_norm @ vecs_norm.T)
        dist = np.clip(dist, 0.0, 2.0)

        try:
            from sklearn.cluster import DBSCAN

            db = DBSCAN(
                eps=self.eps,
                min_samples=self.min_samples,
                metric="precomputed",
            )
            labels = db.fit_predict(dist)
        except ModuleNotFoundError:
            if self.min_samples != 1:
                raise RuntimeError(
                    "scikit-learn is required when SkillMerger.min_samples != 1"
                )
            # DBSCAN with min_samples=1 has no noise points and is exactly the
            # connected components of the eps-neighborhood graph.  The formal
            # benchmark environment intentionally has NumPy but not sklearn;
            # compute that equivalent result without changing the threshold or
            # adding an online package-install dependency.
            labels = np.full(len(skills), -1, dtype=int)
            cluster_id = 0
            for start in range(len(skills)):
                if labels[start] >= 0:
                    continue
                labels[start] = cluster_id
                frontier = [start]
                while frontier:
                    current = frontier.pop()
                    for neighbor in np.flatnonzero(dist[current] <= self.eps):
                        index = int(neighbor)
                        if labels[index] < 0:
                            labels[index] = cluster_id
                            frontier.append(index)
                cluster_id += 1

        clusters: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(idx)
        return clusters

    def _merge_cluster(self, skills: list[CodingSkill]) -> CodingSkill:
        if len(skills) == 1:
            return skills[0]
        prompt = _MERGE_PROMPT.format(
            n=len(skills),
            skills_text=_format_skills_for_merge(skills),
        )
        result = self.llm.extract_json(prompt, system=_MERGE_SYSTEM)
        if result is None or not isinstance(result, dict) or "name" not in result:
            logger.warning("Merge LLM failed; keeping first skill of cluster")
            return skills[0]

        # Collect provenance
        all_sources: list[str] = []
        for s in skills:
            all_sources.extend(s.metadata.source_tasks)

        merged = CodingSkill(
            name=str(result["name"]).strip()[:80],
            document=str(result.get("document", ""))[:500],
            content=str(result.get("content", ""))[:1500],
            actions=list(result.get("actions", [])),
            metadata=SkillMetadata(
                skill_type="functional",
                source_tasks=list(set(all_sources)),
            ),
        )
        logger.debug("Merged %d skills → '%s'", len(skills), merged.name)
        return merged

    def run(self, skills: list[CodingSkill]) -> list[CodingSkill]:
        """Cluster and merge; return deduplicated list."""
        if len(skills) <= 1:
            return skills

        clusters = self._cluster(skills)
        merged: list[CodingSkill] = []

        for cluster_id, indices in clusters.items():
            cluster_skills = [skills[i] for i in indices]
            if cluster_id == -1:
                # DBSCAN noise — pass through individually
                merged.extend(cluster_skills)
            else:
                merged.append(self._merge_cluster(cluster_skills))

        logger.info(
            "Merger: %d skills → %d skills (%d clusters)",
            len(skills), len(merged), len(clusters),
        )
        return merged
