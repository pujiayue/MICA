"""Knowledge Base tool wrappers for ProbeToolRegistry.

Registers search_papers / get_paper_method / get_paper_script as pseudo-probe tools
so they can be managed alongside vLLM-Hook probes in a single registry.

Usage:
    from mirca.critical_agent.kb_tools import register_kb_tools
    from mirca.probes.base_probe import ProbeToolRegistry

    registry = ProbeToolRegistry()
    register_kb_tools(registry, kb_root="knowledge_base")
"""

from __future__ import annotations

from typing import Any

from mirca.critical_agent.knowledge_base import MIKnowledgeBase
from mirca.probes.base_probe import BaseProbe, ProbeResult


class _KBTool(BaseProbe):
    """Adapts a MIKnowledgeBase method into the BaseProbe interface.

    step_id and trajectory_path are not used — KB tools operate on queries,
    not on specific trajectory steps.
    """

    def __init__(self, kb: MIKnowledgeBase, tool_def: dict) -> None:
        super().__init__(hook_dir="", model_name="")
        self._kb = kb
        self._tool_def = tool_def

    @property
    def name(self) -> str:  # type: ignore[override]
        return self._tool_def["function"]["name"]

    @property
    def description(self) -> str:  # type: ignore[override]
        return self._tool_def["function"]["description"]

    def _get_parameters_schema(self) -> dict:
        return self._tool_def["function"]["parameters"]

    def analyze(self, step_id: str, trajectory_path: str, **kwargs) -> ProbeResult:
        """Execute the KB tool. Pass tool arguments via kwargs."""
        try:
            result = self._kb.dispatch_tool_call(self.name, kwargs)
            return ProbeResult(
                step_id=step_id,
                probe_type=self.name,
                metrics={"result": result},
            )
        except Exception as exc:
            return ProbeResult(
                step_id=step_id,
                probe_type=self.name,
                metrics={},
                error=str(exc),
            )

    def to_tool_definition(self) -> dict:
        return self._tool_def


def register_kb_tools(
    registry: Any,  # ProbeToolRegistry
    kb_root: str = "knowledge_base",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> MIKnowledgeBase:
    """Create a MIKnowledgeBase and register its three tools into the given registry.

    Returns the MIKnowledgeBase instance (for direct use if needed).
    """
    kb = MIKnowledgeBase(root_dir=kb_root, embedding_model=embedding_model)
    for tool_def in kb.get_tool_definitions():
        registry.register(_KBTool(kb, tool_def))
    return kb
