"""Base class for vLLM-Hook probe tools."""

import abc
from dataclasses import dataclass
from typing import Any

from mirca.utils.logging import get_logger

logger = get_logger("mirca.probes")


@dataclass
class ProbeResult:
    step_id: str
    probe_type: str
    metrics: dict[str, Any]
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


class BaseProbe(abc.ABC):
    """Abstract base for a vLLM-Hook probe tool."""

    name: str = ""
    description: str = ""

    def __init__(self, hook_dir: str, model_name: str, config: dict[str, Any] | None = None):
        self.hook_dir = hook_dir
        self.model_name = model_name
        self.config = config or {}

    @abc.abstractmethod
    def analyze(self, step_id: str, trajectory_path: str, **kwargs) -> ProbeResult:
        """Run the probe analysis for a given step in a trajectory."""
        ...

    def to_tool_definition(self) -> dict:
        """Return OpenAI function-calling tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._get_parameters_schema(),
            },
        }

    @abc.abstractmethod
    def _get_parameters_schema(self) -> dict:
        ...


class ProbeToolRegistry:
    """Registry of available probe tools, callable by the Critical Agent."""

    def __init__(self):
        self._probes: dict[str, BaseProbe] = {}

    def register(self, probe: BaseProbe) -> None:
        self._probes[probe.name] = probe
        logger.info("Registered probe tool: %s", probe.name)

    def get(self, name: str) -> BaseProbe:
        if name not in self._probes:
            raise KeyError(f"Probe '{name}' not registered. Available: {list(self._probes)}")
        return self._probes[name]

    def get_tool_definitions(self) -> list[dict]:
        return [p.to_tool_definition() for p in self._probes.values()]

    def call(self, tool_name: str, step_id: str, trajectory_path: str,
             **kwargs) -> ProbeResult:
        probe = self.get(tool_name)
        logger.info("Calling probe %s for step %s", tool_name, step_id)
        try:
            return probe.analyze(step_id, trajectory_path, **kwargs)
        except Exception as e:
            logger.error("Probe %s failed: %s", tool_name, e)
            return ProbeResult(step_id=step_id, probe_type=tool_name,
                               metrics={}, error=str(e))
