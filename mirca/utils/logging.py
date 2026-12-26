"""Unified logging interface for MIRCA phases."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

_console = Console()


def get_logger(name: str, log_dir: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.addHandler(RichHandler(console=_console, show_path=False))
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / f"{name}.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
    return logger


class PhaseLogger:
    """Structured JSONL event logger for each MIRCA phase."""

    def __init__(self, phase: str, log_dir: str, run_id: str):
        self.phase = phase
        self.run_id = run_id
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path / f"{run_id}.jsonl", "a")
        self._logger = get_logger(f"mirca.{phase}")

    def log(self, event_type: str, data: dict[str, Any]) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": self.phase,
            "run_id": self.run_id,
            "event_type": event_type,
            "data": data,
        }
        self._file.write(json.dumps(entry) + "\n")
        self._file.flush()
        self._logger.info("[%s] %s", event_type, str(data)[:200])

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
