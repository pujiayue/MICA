"""Extended trajectory recording with step-id and vLLM-Hook state fields."""

import json
import os
import copy
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class TrajectoryStep:
    step_id: str
    step_index: int
    timestamp: str
    action_type: str
    action_content: str
    observation: str
    raw_llm_output: str = ""
    pre_action_state_path: str | None = None  # optional vLLM-Hook snapshot path
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        step_index: int,
        action_type: str,
        action_content: str,
        observation: str,
        raw_llm_output: str = "",
        pre_action_state_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "TrajectoryStep":
        return cls(
            step_id=str(uuid.uuid4()),
            step_index=step_index,
            timestamp=datetime.now(timezone.utc).isoformat(),
            action_type=action_type,
            action_content=action_content,
            observation=observation,
            raw_llm_output=raw_llm_output,
            pre_action_state_path=pre_action_state_path,
            metadata=metadata or {},
        )


@dataclass
class TrajectoryMeta:
    trajectory_id: str
    task_id: str
    task_description: str
    benchmark: str
    started_at: str
    finished_at: str = ""
    success: bool | None = None
    total_steps: int = 0
    model: str = ""
    final_patch: str = ""   # git diff HEAD captured at the end of execution


class TrajectoryRecorder:
    """Records full execution trajectory to JSONL with extended fields.

    Record types in the JSONL:
    - "meta"               : first line, trajectory metadata
    - "step"               : one per ActionEvent (observation may be empty initially)
    - "observation_update" : patches the observation of an already-written step
    - "finish"             : last line, final success flag + patch
    """

    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._steps: list[TrajectoryStep] = []
        self._meta: TrajectoryMeta | None = None
        self._file = None

    def start(
        self,
        trajectory_id: str,
        task_id: str,
        task_description: str,
        benchmark: str,
        model: str,
    ) -> None:
        self._meta = TrajectoryMeta(
            trajectory_id=trajectory_id,
            task_id=task_id,
            task_description=task_description,
            benchmark=benchmark,
            started_at=datetime.now(timezone.utc).isoformat(),
            model=model,
        )
        self._file = open(self.output_path, "w", encoding="utf-8")
        self._write({"record_type": "meta", **asdict(self._meta)})

    def record_step(self, step: TrajectoryStep) -> None:
        self._steps.append(step)
        self._write({"record_type": "step", **asdict(step)})

    def record_observation(self, step_id: str, observation: str) -> None:
        """Persist an observation update for an already-written step.

        Called when ObservationEvent arrives after record_step() was already
        flushed to disk with an empty observation field.
        """
        self._write({
            "record_type": "observation_update",
            "step_id": step_id,
            "observation": observation,
        })

    def restore_prefix(self, steps: list[TrajectoryStep]) -> None:
        """Atomically replace the live log with a clean transactional prefix.

        New L2 invokes this only after its workspace and conversation prepare
        checks pass.  The locator artifact preserves the discarded failed
        suffix; the Act Agent trajectory itself must no longer present those
        actions/observations as accepted history after rollback.
        """
        if self._meta is None:
            raise RuntimeError("cannot restore a trajectory before start()")
        clean = copy.deepcopy(list(steps))
        indexes = [step.step_index for step in clean]
        if indexes != list(range(1, len(clean) + 1)):
            raise ValueError("transactional trajectory prefix must be contiguous")
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
        temporary = self.output_path.with_name(
            f".{self.output_path.name}.{os.getpid()}.restore"
        )
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(
                {"record_type": "meta", **asdict(self._meta)},
                ensure_ascii=False,
            ) + "\n")
            for step in clean:
                handle.write(json.dumps(
                    {"record_type": "step", **asdict(step)},
                    ensure_ascii=False,
                ) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.output_path)
        self._steps = clean
        self._file = self.output_path.open("a", encoding="utf-8")

    def finish(self, success: bool, final_patch: str = "", error: str = "") -> None:
        if self._meta:
            self._meta.success = success
            self._meta.finished_at = datetime.now(timezone.utc).isoformat()
            self._meta.total_steps = len(self._steps)
            self._meta.final_patch = final_patch
            self._write({
                "record_type": "finish",
                "success": success,
                "total_steps": len(self._steps),
                "finished_at": self._meta.finished_at,
                "final_patch": final_patch,
                "error": error,
            })
        if self._file:
            self._file.close()
            self._file = None

    def _write(self, data: dict) -> None:
        if self._file:
            self._file.write(json.dumps(data, ensure_ascii=False) + "\n")
            self._file.flush()

    @staticmethod
    def load(trajectory_path: str | Path) -> tuple[TrajectoryMeta, list[TrajectoryStep]]:
        """Load a saved trajectory JSONL file.

        Applies all observation_update records so that each step's observation
        reflects the final persisted value.
        """
        path = Path(trajectory_path)
        if not path.exists():
            raise FileNotFoundError(f"Trajectory not found: {trajectory_path}")

        meta = None
        steps: list[TrajectoryStep] = []
        step_by_id: dict[str, TrajectoryStep] = {}

        with open(path, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                rtype = record.pop("record_type", None)

                if rtype == "meta":
                    meta = TrajectoryMeta(**{
                        k: v for k, v in record.items()
                        if k in TrajectoryMeta.__dataclass_fields__
                    })

                elif rtype == "step":
                    step = TrajectoryStep(**{
                        k: v for k, v in record.items()
                        if k in TrajectoryStep.__dataclass_fields__
                    })
                    steps.append(step)
                    step_by_id[step.step_id] = step

                elif rtype == "observation_update":
                    sid = record.get("step_id")
                    obs = record.get("observation", "")
                    if sid and sid in step_by_id:
                        step_by_id[sid].observation = obs

                elif rtype == "finish" and meta is not None:
                    for k in ("success", "total_steps", "finished_at", "final_patch"):
                        if k in record:
                            setattr(meta, k, record[k])

        if meta is None:
            raise ValueError(f"No meta record found in {trajectory_path}")
        return meta, steps
