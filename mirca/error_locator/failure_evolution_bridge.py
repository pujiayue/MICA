"""
Bridges LocationLoop output → FailureCaseCollector → SkillEvolver.

Flow:
  for each failed trajectory:
    LocationLoop.run() locates the critical error step
    on_located callback fires → location_result_to_failure_case() → FailureCaseCollector
  SkillEvolver.evolve(library, collector) → updated SkillLibrary
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from mirca.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep
from mirca.error_locator.location_loop import LocationLoop, LocationLoopResult
from mirca.skills.failure_bridge import FailureCase, FailureCaseCollector, SkillEvolver
from mirca.skills.skill_model import SkillLibrary

logger = logging.getLogger(__name__)


def location_result_to_failure_case(
    result: LocationLoopResult,
    meta: TrajectoryMeta,
    steps: list[TrajectoryStep],
    epoch: int = 0,
) -> FailureCase:
    """Convert a successful LocationLoopResult into a FailureCase for skill evolution.

    Extracts `failed_action` from the error step (1-based index → 0-based offset).
    """
    failed_action: Optional[str] = None
    if result.error_step_index is not None:
        step_idx = result.error_step_index - 1  # 1-based → 0-based
        if 0 <= step_idx < len(steps):
            failed_action = steps[step_idx].action_content[:300]

    return FailureCase(
        trajectory_id=result.trajectory_id,
        task_id=result.task_id,
        task_description=meta.task_description[:500],
        error_step_id=result.error_step_id,
        error_type=result.error_type,
        failed_action=failed_action,
        epoch=epoch,
    )


class FailureDrivenEvolutionPipeline:
    """
    End-to-end pipeline: failed trajectories → locate error steps → collect failure
    cases → evolve skill library.

    Usage:
        pipeline = FailureDrivenEvolutionPipeline.create(
            locator_config=cfg, replay_config=cfg, mock=True
        )
        evolved = pipeline.run(
            trajectory_paths=failed_paths,
            library=current_library,
            epoch=1,
            reward=0.3,
        )
    """

    def __init__(
        self,
        locator_config: dict[str, Any],
        replay_config: dict[str, Any],
        llm,
        embed_service,
        loop_kwargs: Optional[dict[str, Any]] = None,
    ):
        self.locator_config = locator_config
        self.replay_config = replay_config
        self.llm = llm
        self.embed_service = embed_service
        self.loop_kwargs: dict[str, Any] = loop_kwargs or {}
        self.collector = FailureCaseCollector()
        self.evolver = SkillEvolver(llm, embed_service)

    @classmethod
    def create(
        cls,
        locator_config: dict[str, Any],
        replay_config: dict[str, Any],
        mock: bool = False,
        loop_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> "FailureDrivenEvolutionPipeline":
        """Convenience factory. Use mock=True for tests (no GPU / API required)."""
        from mirca.skills.embedding_service import make_embedding_service
        from mirca.skills.llm_client import make_llm_client

        llm = make_llm_client(mock=mock)
        embed = make_embedding_service(mock=mock)
        return cls(locator_config, replay_config, llm, embed, loop_kwargs=loop_kwargs, **kwargs)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        trajectory_paths: list[str],
        library: SkillLibrary,
        epoch: int = 0,
        reward: float = 0.0,
    ) -> SkillLibrary:
        """
        Process a batch of failed trajectories, collect failure cases, evolve library.

        Args:
            trajectory_paths: Paths to failed-trajectory JSONL files.
            library:          Current skill library (not mutated in-place).
            epoch:            Current evolution epoch (for rolling-window pruning).
            reward:           Proxy quality signal for the snapshot manager
                              (e.g. fraction of tasks that passed after last update).

        Returns:
            Evolved SkillLibrary; identical to input if no failures found or
            the LLM proposes no_change.
        """
        located_count = 0
        for path in trajectory_paths:
            try:
                if self._process_trajectory(path, epoch):
                    located_count += 1
            except Exception as exc:
                logger.warning(
                    "FailureDrivenEvolutionPipeline: error processing %s: %s", path, exc
                )

        logger.info(
            "FailureDrivenEvolutionPipeline: epoch=%d located=%d/%d pool_size=%d",
            epoch, located_count, len(trajectory_paths), len(self.collector),
        )

        return self.evolver.evolve(library, self.collector, reward=reward)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_trajectory(self, trajectory_path: str, epoch: int) -> bool:
        """Run LocationLoop on one trajectory; add result to collector if located.

        Returns True when the error step was successfully located.
        """
        located_flag = [False]

        def on_located(
            result: LocationLoopResult,
            meta: TrajectoryMeta,
            steps: list[TrajectoryStep],
        ) -> None:
            case = location_result_to_failure_case(result, meta, steps, epoch=epoch)
            self.collector.add(case)
            located_flag[0] = True

        loop = LocationLoop(
            locator_config=self.locator_config,
            replay_config=self.replay_config,
            on_located=on_located,
            **self.loop_kwargs,
        )
        loop.run(trajectory_path)
        return located_flag[0]
