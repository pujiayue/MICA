"""Contrastive memory: stores successful trajectories for comparison."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mirca.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryStep, TrajectoryRecorder
from mirca.utils.logging import get_logger

logger = get_logger("mirca.contrastive_memory")


@dataclass
class MemoryEntry:
    trajectory_id: str
    task_id: str
    task_type: str      # e.g., "swebench_lite"
    success: bool
    key_steps: list[dict]  # [{step_id, action_type, action_content, observation[:200]}]
    internal_states: dict   # {step_id: {probe_name: metrics}}
    final_patch: str = ""   # git diff patch for successful trajectories
    task_description: str = ""  # task description for similarity search
    provenance: dict = field(default_factory=dict)  # immutable train/source evidence
    artifact_schema_version: int | None = None  # frozen-artifact validator metadata


@dataclass
class DiffReport:
    fail_step_id: str
    success_step_id: str
    attention_diff: dict[str, float]
    logits_diff: dict[str, float]
    hidden_state_diff: dict[str, float]
    summary: str


class ContrastiveMemory:
    """
    Stores trajectory summaries (successful and failed) for contrastive analysis.

    Allows retrieval of similar successful trajectories given a failed one,
    and comparison of internal states at key steps.
    """

    def __init__(self, memory_dir: str = "data/contrastive_memory"):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._entries: list[MemoryEntry] = []
        self._load_all()

    def add_trajectory(
        self,
        trajectory_path: str,
        internal_states: dict[str, dict] | None = None,
        final_patch: str = "",
        success: bool | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        """Add a trajectory to memory with an optional verified outcome.

        ``TrajectoryMeta.success`` describes the trajectory at export time and
        may still be false for a replay that was validated externally.  Formal
        training callers must therefore pass ``success=True`` only after the
        official recovery validator succeeds.  Leaving ``success`` unset keeps
        the legacy behavior for non-formal/contrastive uses.
        """
        meta, steps = TrajectoryRecorder.load(trajectory_path)
        key_steps = [
            {
                "step_id": s.step_id,
                "step_index": s.step_index,
                "action_type": s.action_type,
                "action_content": s.action_content[:200],
                "observation": s.observation[:200],
            }
            for s in steps
        ]
        # Use patch from meta if not explicitly provided
        if not final_patch and hasattr(meta, "final_patch"):
            final_patch = getattr(meta, "final_patch", "") or ""
        entry = MemoryEntry(
            trajectory_id=meta.trajectory_id,
            task_id=meta.task_id,
            task_type=meta.benchmark,
            success=bool(meta.success) if success is None else bool(success),
            key_steps=key_steps,
            internal_states=internal_states or {},
            final_patch=final_patch[:3000],  # cap at 3000 chars
            task_description=meta.task_description[:500] if meta.task_description else "",
            provenance=provenance or {},
        )
        self._entries.append(entry)
        self._save_entry(entry)
        logger.info("Added trajectory %s (success=%s) to contrastive memory",
                    meta.trajectory_id, meta.success)

    def retrieve_similar(
        self,
        task_type: str,
        fail_trajectory_path: str,
        top_k: int = 3,
        require_patch: bool = False,
    ) -> list[MemoryEntry]:
        """Retrieve similar successful trajectories.

        Similarity is computed as:
        - Repo prefix match (same repo = high priority): 0.5 bonus
        - Keyword overlap between task descriptions: up to 0.5
        - Action type overlap (fallback): up to 0.3
        """
        fail_meta, fail_steps = TrajectoryRecorder.load(fail_trajectory_path)
        fail_task_id = fail_meta.task_id or ""
        fail_repo = fail_task_id.split("__")[0] if "__" in fail_task_id else ""
        fail_desc_words = set((fail_meta.task_description or "").lower().split())
        fail_actions = {s.action_type for s in fail_steps}

        candidates = [e for e in self._entries
                      if e.success and e.task_type == task_type
                      and e.task_id != fail_task_id]  # exclude same task (self-reference)
        if require_patch:
            candidates = [e for e in candidates if e.final_patch]

        def similarity(entry: MemoryEntry) -> float:
            score = 0.0
            # Repo prefix match
            entry_repo = entry.task_id.split("__")[0] if "__" in entry.task_id else ""
            if fail_repo and entry_repo == fail_repo:
                score += 0.5
            # Task description keyword overlap
            entry_words = set(entry.task_description.lower().split())
            if fail_desc_words and entry_words:
                overlap = len(fail_desc_words & entry_words) / len(fail_desc_words | entry_words)
                score += 0.4 * overlap
            # Action type overlap (fallback)
            entry_actions = {s["action_type"] for s in entry.key_steps}
            union = fail_actions | entry_actions
            if union:
                score += 0.1 * len(fail_actions & entry_actions) / len(union)
            return score

        candidates.sort(key=similarity, reverse=True)
        return candidates[:top_k]

    def compare_step_internals(
        self,
        fail_step_id: str,
        fail_internal_states: dict,
        success_entry: MemoryEntry,
        success_step_index: int,
    ) -> DiffReport:
        """Compute diff between a failed step's internals and a comparable success step."""
        success_steps = [s for s in success_entry.key_steps
                         if s["step_index"] == success_step_index]
        success_step_id = success_steps[0]["step_id"] if success_steps else ""
        success_states = success_entry.internal_states.get(success_step_id, {})

        # Guard: if success_states is empty, the diff would just be fail values minus zero,
        # which produces misleading "diffs". Return empty DiffReport in this case.
        if not success_states:
            return DiffReport(
                fail_step_id=fail_step_id,
                success_step_id=success_step_id,
                attention_diff={},
                logits_diff={},
                hidden_state_diff={},
                summary="No internal states available for success trajectory — diff skipped.",
            )

        def diff_dict(fail_d: dict, succ_d: dict) -> dict[str, float]:
            result = {}
            for key in set(fail_d) | set(succ_d):
                fv = fail_d.get(key, 0.0)
                sv = succ_d.get(key, 0.0)
                if isinstance(fv, (int, float)) and isinstance(sv, (int, float)):
                    result[key] = float(fv) - float(sv)
            return result

        fail_attn = fail_internal_states.get("get_attention_to_goal", {})
        succ_attn = success_states.get("get_attention_to_goal", {})
        fail_logits = fail_internal_states.get("get_logits_entropy", {})
        succ_logits = success_states.get("get_logits_entropy", {})
        fail_hs = fail_internal_states.get("get_hidden_state_norm", {}).get("layer_norms", {})
        succ_hs = success_states.get("get_hidden_state_norm", {}).get("layer_norms", {})

        attn_diff = diff_dict(fail_attn, succ_attn)
        logits_diff = diff_dict(fail_logits, succ_logits)
        hs_diff = diff_dict(
            {str(k): v for k, v in fail_hs.items()},
            {str(k): v for k, v in succ_hs.items()},
        )

        summary_parts = []
        if attn_diff.get("attention_to_goal", 0) < -0.2:
            summary_parts.append(
                f"Attention to goal is {abs(attn_diff['attention_to_goal']):.2f} lower than success"
            )
        if logits_diff.get("logits_entropy", 0) > 0.5:
            summary_parts.append(
                f"Logits entropy is {logits_diff['logits_entropy']:.2f} higher (more uncertain)"
            )
        summary = "; ".join(summary_parts) if summary_parts else "No significant differences found"

        return DiffReport(
            fail_step_id=fail_step_id,
            success_step_id=success_step_id,
            attention_diff=attn_diff,
            logits_diff=logits_diff,
            hidden_state_diff=hs_diff,
            summary=summary,
        )

    def _save_entry(self, entry: MemoryEntry) -> None:
        out = self.memory_dir / f"{entry.trajectory_id}.json"
        with open(out, "w", encoding="utf-8") as f:
            payload = {
                "trajectory_id": entry.trajectory_id,
                "task_id": entry.task_id,
                "task_type": entry.task_type,
                "success": entry.success,
                "key_steps": entry.key_steps,
                "internal_states": entry.internal_states,
                "final_patch": entry.final_patch,
                "task_description": entry.task_description,
                "provenance": entry.provenance,
            }
            if entry.artifact_schema_version is not None:
                payload["artifact_schema_version"] = entry.artifact_schema_version
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _load_all(self) -> None:
        for json_file in self.memory_dir.glob("*.json"):
            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            # Handle older entries without new fields
            data.setdefault("final_patch", "")
            data.setdefault("task_description", "")
            data.setdefault("provenance", {})
            self._entries.append(MemoryEntry(**data))
        logger.info("Loaded %d entries from contrastive memory", len(self._entries))
