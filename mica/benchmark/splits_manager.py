"""Multi-benchmark splits manager.

Manages train/test splits across multiple benchmarks in a single
data/multi_splits.json file with the structure:

{
  "swebench_lite": {"train": [...], "test": [...]},
  "tau_bench_airline": {"train": [...], "test": [...]},
  "intercode_bash": {"train": [...], "test": [...]}
}
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


class MultiSplitsManager:
    """Read/write multi-benchmark train/test splits."""

    def __init__(self, splits_file: str = "data/multi_splits.json"):
        self.splits_file = Path(splits_file)
        self._data: dict[str, dict[str, list[str]]] = {}
        if self.splits_file.exists():
            self._load()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _load(self) -> None:
        with open(self.splits_file) as f:
            self._data = json.load(f)

    def save(self) -> None:
        self.splits_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.splits_file, "w") as f:
            json.dump(self._data, f, indent=2)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_train_ids(self, benchmark: str) -> list[str]:
        return self._data.get(benchmark, {}).get("train", [])

    def get_test_ids(self, benchmark: str) -> list[str]:
        return self._data.get(benchmark, {}).get("test", [])

    def benchmarks(self) -> list[str]:
        return list(self._data.keys())

    def summary(self) -> dict[str, Any]:
        return {
            bench: {"train": len(v["train"]), "test": len(v["test"])}
            for bench, v in self._data.items()
        }

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def set_splits(
        self, benchmark: str, train_ids: list[str], test_ids: list[str]
    ) -> None:
        self._data[benchmark] = {"train": train_ids, "test": test_ids}

    def generate_splits(
        self,
        benchmark: str,
        all_ids: list[str],
        train_ratio: float = 0.8,
        seed: int = 42,
    ) -> tuple[list[str], list[str]]:
        """Randomly split ids, store, and return (train_ids, test_ids)."""
        shuffled = all_ids[:]
        random.Random(seed).shuffle(shuffled)
        cut = int(len(shuffled) * train_ratio)
        train_ids, test_ids = shuffled[:cut], shuffled[cut:]
        self.set_splits(benchmark, train_ids, test_ids)
        return train_ids, test_ids

    # ------------------------------------------------------------------
    # Migration helper
    # ------------------------------------------------------------------

    def import_swebench_splits(self, legacy_splits_file: str = "data/splits.json") -> None:
        """Import existing flat swebench_lite splits into multi-format."""
        path = Path(legacy_splits_file)
        if not path.exists():
            return
        with open(path) as f:
            legacy = json.load(f)
        train = legacy.get("train", [])
        test = legacy.get("test", [])
        self.set_splits("swebench_lite", train, test)
