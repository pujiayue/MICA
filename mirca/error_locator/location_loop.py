"""Location Loop: iterative error location with replay-based verification."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from typing import Callable, Optional

from mirca.act_agent.trajectory_recorder import TrajectoryRecorder, TrajectoryMeta, TrajectoryStep
from mirca.act_agent.replay_engine import ReplayEngine, StepLevelReplayEngine
from mirca.error_locator.error_locator import ErrorLocatorAgent, LocationResult
from mirca.utils.logging import PhaseLogger, get_logger
from mirca.utils.telemetry import StatusCode, tracer

logger = get_logger("mirca.location_loop")


@dataclass
class LocationLoopResult:
    trajectory_id: str
    task_id: str
    error_step_id: str | None         # UUID; None when exhausted
    error_step_index: int | None      # 1-based index; None when exhausted
    error_type: str | None            # error category; None when exhausted
    exhausted: bool
    rounds_used: int
    attempts: list[dict] = field(default_factory=list)


class LocationLoop:
    """
    Iteratively locates the critical failure step in a failed trajectory.

    Algorithm (max 10 rounds):
    1. ErrorLocatorAgent proposes a candidate_step_index
    2. ReplayEngine replays trajectory, skipping that step
    3. If new trajectory succeeds → found the error step, exit
    4. If still fails → add to previous_attempts, retry with context
    5. After 10 rounds → exhausted=True, discard sample

    Log output: logs/phase2_error_location/{trajectory_id}.jsonl
    """

    MAX_ROUNDS = 10

    def __init__(
        self,
        locator_config: dict[str, Any],
        replay_config: dict[str, Any],
        log_dir: str = "logs/phase2_error_location",
        replay_output_dir: str = "data/trajectories/train/replays",
        use_step_level_replay: bool = False,
        skip_replay: bool = False,
        on_located: Optional[
            Callable[["LocationLoopResult", TrajectoryMeta, list[TrajectoryStep]], None]
        ] = None,
    ):
        self.locator = ErrorLocatorAgent(locator_config)
        self.replay_output_dir = replay_output_dir
        self.log_dir = log_dir
        self.use_step_level_replay = use_step_level_replay
        self.skip_replay = skip_replay
        self._on_located = on_located

        if use_step_level_replay:
            self._step_replay = StepLevelReplayEngine(
                replay_config, trajectory_dir=replay_output_dir
            )
            self._legacy_replay = None
        else:
            self._legacy_replay = ReplayEngine(
                replay_config, trajectory_dir=replay_output_dir
            )
            self._step_replay = None

    def run(self, trajectory_path: str) -> LocationLoopResult:
        """Run the location loop on a single failed trajectory.

        Args:
            trajectory_path: Path to the JSONL trajectory file.

        Returns:
            LocationLoopResult with error_step_id and error_type if found,
            or exhausted=True if all 10 rounds failed.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)

        if meta.success:
            logger.warning(
                "Trajectory %s is marked success=True; location loop expects failures.",
                meta.trajectory_id,
            )

        with tracer().start_as_current_span("location_loop.run") as root_span:
            root_span.set_attribute("mirca.trajectory_id", meta.trajectory_id)
            root_span.set_attribute("mirca.task_id", meta.task_id)
            root_span.set_attribute("mirca.total_steps", len(steps))

            with PhaseLogger("error_location", self.log_dir, meta.trajectory_id) as phase_log:
                phase_log.log("loop_start", {
                    "trajectory_id": meta.trajectory_id,
                    "task_id": meta.task_id,
                    "total_steps": len(steps),
                    "trajectory_path": trajectory_path,
                })

                previous_attempts: list[LocationResult] = []
                replay_result_text = ""

                for round_num in range(1, self.MAX_ROUNDS + 1):
                    with tracer().start_as_current_span("location_loop.round") as round_span:
                        round_span.set_attribute("mirca.round", round_num)
                        round_span.set_attribute("mirca.trajectory_id", meta.trajectory_id)
                        round_span.set_attribute("mirca.task_id", meta.task_id)

                        phase_log.log("round_start", {"round": round_num})

                        # Step 1: Error Locator proposes candidate
                        try:
                            location = self.locator.analyze(
                                meta,
                                steps,
                                previous_attempts if previous_attempts else None,
                                replay_result_text if replay_result_text else None,
                            )
                        except Exception as e:
                            logger.error("Locator failed at round %d: %s", round_num, e)
                            phase_log.log("locator_error", {"round": round_num, "error": str(e)})
                            round_span.record_exception(e)
                            round_span.set_status(StatusCode.ERROR, str(e))
                            break

                        round_span.set_attribute("mirca.candidate_step_index",
                                                 location.candidate_step_index or -1)
                        round_span.set_attribute("mirca.candidate_step_id",
                                                 location.candidate_step_id or "")
                        round_span.set_attribute("mirca.error_category",
                                                 location.error_category or "")

                        phase_log.log("location_proposed", {
                            "round": round_num,
                            "candidate_step_index": location.candidate_step_index,
                            "candidate_step_id": location.candidate_step_id,
                            "confidence": location.confidence,
                            "error_category": location.error_category,
                            "hypothesis": location.failure_hypothesis,
                        })

                        # Fast path: skip replay, trust LLM answer directly
                        if self.skip_replay:
                            phase_log.log("replay_skipped", {
                                "round": round_num,
                                "candidate_step_index": location.candidate_step_index,
                            })
                            result = LocationLoopResult(
                                trajectory_id=meta.trajectory_id,
                                task_id=meta.task_id,
                                error_step_id=location.candidate_step_id,
                                error_step_index=location.candidate_step_index,
                                error_type=location.error_category,
                                exhausted=False,
                                rounds_used=round_num,
                                attempts=[{
                                    "round": 1,
                                    "step_index": location.candidate_step_index,
                                    "error_type": location.error_category,
                                    "hypothesis": location.failure_hypothesis,
                                }],
                            )
                            phase_log.log("loop_success", {
                                "error_step_index": location.candidate_step_index,
                                "error_step_id": location.candidate_step_id,
                                "error_type": location.error_category,
                                "rounds": round_num,
                                "replay_skipped": True,
                            })
                            self._fire_on_located(result, meta, steps)
                            return result

                        # Skip duplicate candidates (same step UUID already tried)
                        already_tried = any(
                            a.candidate_step_id == location.candidate_step_id
                            for a in previous_attempts
                        )
                        if already_tried:
                            phase_log.log("duplicate_candidate", {
                                "round": round_num,
                                "step_id": location.candidate_step_id,
                                "step_index": location.candidate_step_index,
                            })
                            round_span.set_attribute("mirca.duplicate", True)
                            previous_attempts.append(location)
                            replay_result_text = (
                                f"Step {location.candidate_step_index} was already tried. "
                                f"Choose a different step."
                            )
                            continue

                        # Step 2: Replay with skip intervention
                        replay_success, replay_result_text = self._do_replay(
                            trajectory_path, location, round_num, phase_log
                        )

                        round_span.set_attribute("mirca.replay_success",
                                                 replay_success if replay_success is not None else False)
                        round_span.set_attribute("mirca.replay_error", replay_success is None)

                        if replay_success is None:
                            # Replay encountered an error; try next round
                            previous_attempts.append(location)
                            continue

                        # Step 3: Check if replay succeeded → found the root cause
                        if replay_success:
                            round_span.set_attribute("mirca.found", True)
                            result = LocationLoopResult(
                                trajectory_id=meta.trajectory_id,
                                task_id=meta.task_id,
                                error_step_id=location.candidate_step_id,
                                error_step_index=location.candidate_step_index,
                                error_type=location.error_category,
                                exhausted=False,
                                rounds_used=round_num,
                                attempts=[
                                    {
                                        "round": i + 1,
                                        "step_index": a.candidate_step_index,
                                        "error_type": a.error_category,
                                        "hypothesis": a.failure_hypothesis,
                                    }
                                    for i, a in enumerate(previous_attempts + [location])
                                ],
                            )
                            phase_log.log("loop_success", {
                                "error_step_index": location.candidate_step_index,
                                "error_step_id": location.candidate_step_id,
                                "error_type": location.error_category,
                                "rounds": round_num,
                            })
                            root_span.set_attribute("mirca.found", True)
                            root_span.set_attribute("mirca.rounds_used", round_num)
                            root_span.set_attribute("mirca.error_type",
                                                    location.error_category or "")
                            self._fire_on_located(result, meta, steps)
                            return result

                        # Step 4: Still failed → continue with updated context
                        previous_attempts.append(location)

                # Exhausted all rounds
                phase_log.log("loop_exhausted", {
                    "rounds_used": self.MAX_ROUNDS,
                    "attempts_count": len(previous_attempts),
                })
                root_span.set_attribute("mirca.found", False)
                root_span.set_attribute("mirca.rounds_used", self.MAX_ROUNDS)
                root_span.set_attribute("mirca.exhausted", True)
                return LocationLoopResult(
                    trajectory_id=meta.trajectory_id,
                    task_id=meta.task_id,
                    error_step_id=None,
                    error_step_index=None,
                    error_type=None,
                    exhausted=True,
                    rounds_used=self.MAX_ROUNDS,
                    attempts=[
                        {
                            "round": i + 1,
                            "step_index": a.candidate_step_index,
                            "error_type": a.error_category,
                        }
                        for i, a in enumerate(previous_attempts)
                    ],
                )

    def _do_replay(
        self,
        trajectory_path: str,
        location: LocationResult,
        round_num: int,
        phase_log: PhaseLogger,
    ) -> tuple[bool | None, str]:
        """Execute replay and return (success_flag, result_text).

        Returns (None, error_text) on replay error so the loop can continue.
        """
        try:
            if self.use_step_level_replay and self._step_replay is not None:
                state = self._step_replay.replay_until(
                    trajectory_path=trajectory_path,
                    step_id=location.candidate_step_id,
                )
                task_result = self._step_replay.inject_and_continue(
                    state=state,
                    intervention=(
                        f"Skip step {location.candidate_step_index} entirely. "
                        f"Do not repeat it. Continue from the next logical step."
                    ),
                    output_dir=self.replay_output_dir,
                )
                success = task_result.success
                new_path = task_result.trajectory_path
                total_steps = task_result.total_steps
            else:
                replay_result = self._legacy_replay.replay_with_intervention(
                    trajectory_path=trajectory_path,
                    intervention_step_id=location.candidate_step_id,
                    intervention_type="skip",
                    output_dir=self.replay_output_dir,
                )
                success = replay_result.success
                new_path = replay_result.new_trajectory_path
                total_steps = replay_result.total_steps

            phase_log.log("replay_done", {
                "round": round_num,
                "success": success,
                "new_trajectory": new_path,
                "total_steps": total_steps,
            })

            result_text = (
                f"Replay result after skipping step {location.candidate_step_index}: "
                f"{'SUCCESS' if success else 'STILL FAILED'}. "
                f"New trajectory had {total_steps} steps."
            )
            return success, result_text

        except Exception as e:
            logger.error("Replay failed at round %d: %s", round_num, e)
            phase_log.log("replay_error", {"round": round_num, "error": str(e)})
            return None, f"Replay error at round {round_num}: {e}"

    def _fire_on_located(
        self,
        result: "LocationLoopResult",
        meta: TrajectoryMeta,
        steps: list[TrajectoryStep],
    ) -> None:
        if self._on_located is None:
            return
        try:
            self._on_located(result, meta, steps)
        except Exception as exc:
            logger.warning("on_located callback raised: %s", exc)

    @staticmethod
    def save_results(results: list[LocationLoopResult], output_path: str) -> None:
        """Save labeled results to JSONL (only non-exhausted entries)."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with open(path, "w", encoding="utf-8") as f:
            for r in results:
                if not r.exhausted:
                    entry = {
                        "trajectory_id": r.trajectory_id,
                        "task_id": r.task_id,
                        "error_step_id": r.error_step_id,
                        "error_step_index": r.error_step_index,
                        "error_type": r.error_type,
                        "exhausted": False,
                        "rounds_used": r.rounds_used,
                    }
                    f.write(json.dumps(entry) + "\n")
                    count += 1
        logger.info("Saved %d labeled samples to %s", count, output_path)
