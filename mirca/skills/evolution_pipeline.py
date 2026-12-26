"""
Main orchestration pipeline for MIRCA skills evolution.
Adapted from SkillX pipeline.py IterativeSkillPipeline.

Usage (offline batch extraction):
    pipeline = SkillEvolutionPipeline.create(mock=False)
    library = pipeline.run(
        traj_dir="data/trajectories/train",
        output_path="data/skills/library.json",
        num_epochs=2,
    )

Usage (inject into Act Agent before task):
    injector = pipeline.make_injector()
    context = injector.build_task_context(task_description, skills)
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from .embedding_service import EmbeddingService, MockEmbeddingService, make_embedding_service
from .failure_bridge import (
    EvolutionSnapshotManager,
    FailureCaseCollector,
    SkillEvolver,
)
from .llm_client import LLMClient, MockLLMClient, make_llm_client
from .skill_extractor import SWEBenchSkillExtractor
from .skill_filter import SkillFilter
from .skill_injector import SkillInjector
from .skill_merger import SkillMerger
from .skill_model import SkillLibrary
from .skill_retriever import SkillRetriever
from .trajectory_adapter import load_all_trajectories, iter_trajectories

logger = logging.getLogger(__name__)


class SkillEvolutionPipeline:
    """
    Full pipeline: trajectory loading → extraction → filtering → clustering/merging
    → library update → optional failure-driven evolution → persistence.

    Mirrors SkillX IterativeSkillPipeline but adapted for SWE-Bench coding tasks.
    """

    def __init__(
        self,
        llm: LLMClient | MockLLMClient,
        embed_service: EmbeddingService | MockEmbeddingService,
        reward_threshold: float = 0.5,
        use_llm_filter: bool = True,
        dbscan_eps: float = 0.15,
        max_concurrent: int = 4,
    ):
        self.llm = llm
        self.embed = embed_service
        self.reward_threshold = reward_threshold
        self.max_concurrent = max_concurrent

        self.extractor = SWEBenchSkillExtractor(llm)
        self.filter = SkillFilter(llm, use_llm_stage=use_llm_filter)
        self.merger = SkillMerger(embed_service, llm, eps=dbscan_eps)
        self.evolver = SkillEvolver(llm, embed_service)
        self.case_collector = FailureCaseCollector()

    # ---- factory ----------------------------------------------------------

    @classmethod
    def create(
        cls,
        mock: bool = False,
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        embed_model: Optional[str] = None,
        **kwargs,
    ) -> "SkillEvolutionPipeline":
        """Convenience factory. Use mock=True for tests (no GPU/API needed)."""
        llm_kw = {}
        if llm_model:
            llm_kw["model"] = llm_model
        if llm_base_url:
            llm_kw["base_url"] = llm_base_url
        if llm_api_key:
            llm_kw["api_key"] = llm_api_key
        embed_kw = {}
        if embed_model:
            embed_kw["model_name"] = embed_model

        llm = make_llm_client(mock=mock, **llm_kw)
        embed = make_embedding_service(mock=mock, **embed_kw)
        return cls(llm=llm, embed_service=embed, **kwargs)

    # ---- core epoch -------------------------------------------------------

    def _run_epoch(
        self,
        traj_dir: str | Path,
        library: SkillLibrary,
        epoch: int,
        max_traj: Optional[int] = None,
    ) -> dict:
        """Run one extraction epoch. Returns stats dict."""
        trajs = load_all_trajectories(
            traj_dir,
            reward_filter=self.reward_threshold,
            max_count=max_traj,
        )
        logger.info("[Epoch %d] Loaded %d successful trajectories", epoch, len(trajs))

        if not trajs:
            logger.warning("[Epoch %d] No trajectories meet reward threshold", epoch)
            return {"epoch": epoch, "extracted": 0, "kept": 0, "merged": 0}

        # Step 1: extract
        raw_skills = self.extractor.extract_batch(trajs)
        logger.info("[Epoch %d] Extracted %d raw skills", epoch, len(raw_skills))

        # Step 2: filter
        filtered = self.filter.filter_batch(raw_skills)
        logger.info("[Epoch %d] After filter: %d skills", epoch, len(filtered))

        # Step 3: cluster + merge
        if len(filtered) > 1:
            merged = self.merger.run(filtered)
        else:
            merged = filtered
        logger.info("[Epoch %d] After merge: %d skills", epoch, len(merged))

        # Step 4: update library
        library.merge(merged, epoch=epoch)

        return {
            "epoch": epoch,
            "trajectories": len(trajs),
            "extracted": len(raw_skills),
            "kept": len(filtered),
            "merged": len(merged),
            "library_size": len(library),
        }

    def run(
        self,
        traj_dir: str | Path,
        output_path: Optional[str | Path] = None,
        num_epochs: int = 1,
        max_traj_per_epoch: Optional[int] = None,
        checkpoint_dir: Optional[str | Path] = None,
    ) -> SkillLibrary:
        """
        Full multi-epoch pipeline.

        Args:
            traj_dir: Directory containing *.jsonl trajectory files.
            output_path: Where to save the final SkillLibrary JSON.
            num_epochs: How many extraction epochs to run.
            max_traj_per_epoch: Limit per epoch (useful for fast testing).
            checkpoint_dir: If set, save a checkpoint after each epoch.

        Returns:
            Built SkillLibrary.
        """
        library = SkillLibrary()
        all_stats = []

        for epoch in range(1, num_epochs + 1):
            stats = self._run_epoch(traj_dir, library, epoch, max_traj=max_traj_per_epoch)
            all_stats.append(stats)
            logger.info("[Epoch %d] Stats: %s", epoch, stats)

            if checkpoint_dir:
                ck_path = Path(checkpoint_dir) / f"library_epoch{epoch}.json"
                library.save(ck_path)

        if output_path:
            library.save(output_path)

        logger.info(
            "Pipeline complete. Final library: %d skills across %d epochs",
            len(library), num_epochs,
        )
        return library

    # ---- async variant (optional) -----------------------------------------

    async def run_async(
        self,
        traj_dir: str | Path,
        output_path: Optional[str | Path] = None,
        num_epochs: int = 1,
        max_traj_per_epoch: Optional[int] = None,
    ) -> SkillLibrary:
        """Async wrapper — extraction is parallelised per trajectory."""
        library = SkillLibrary()

        for epoch in range(1, num_epochs + 1):
            trajs = load_all_trajectories(
                traj_dir,
                reward_filter=self.reward_threshold,
                max_count=max_traj_per_epoch,
            )
            if not trajs:
                continue

            raw_skills = await self.extractor.extract_batch_async(
                trajs, max_concurrent=self.max_concurrent
            )
            filtered = self.filter.filter_batch(raw_skills)
            merged = self.merger.run(filtered) if len(filtered) > 1 else filtered
            library.merge(merged, epoch=epoch)

        if output_path:
            library.save(output_path)
        return library

    # ---- retrieval helpers ------------------------------------------------

    def make_retriever(self, library: SkillLibrary) -> SkillRetriever:
        """Build a SkillRetriever loaded with the given library."""
        retriever = SkillRetriever(self.embed)
        retriever.load_library(library)
        return retriever

    def make_injector(self, max_chars: int = 3000) -> SkillInjector:
        return SkillInjector(max_chars=max_chars)

    # ---- evolution loop (failure-driven) ----------------------------------

    def evolve_from_failures(
        self,
        library: SkillLibrary,
        reward: float = 0.0,
    ) -> SkillLibrary:
        """
        Trigger one evolution step using accumulated failure cases.
        Call this after each batch of new trajectories is processed.
        """
        return self.evolver.evolve(library, self.case_collector, reward=reward)
