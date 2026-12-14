"""What every task provides: items, the request, parsing, scoring and aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from polish_llm_bench.data.io import read_jsonl
from polish_llm_bench.data.manifest import TASK_FILES
from polish_llm_bench.metrics.stats import mean
from polish_llm_bench.paths import repo_root
from polish_llm_bench.providers.base import ChatRequest, ChatResponse


class Task:
    name = "base"
    primary = ""
    metric_names: tuple[str, ...] = ()
    max_output_tokens = 1024

    def __init__(self, root: Path | None = None):
        self.root = root or repo_root()
        self._items: list[dict] | None = None

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    def items(self) -> list[dict]:
        if self._items is None:
            self._items = read_jsonl(self.data_dir / TASK_FILES[self.name])
        return self._items

    def build_request(self, item: dict) -> ChatRequest:  # pragma: no cover - abstract
        raise NotImplementedError

    def parse(self, item: dict, response: ChatResponse) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def score(self, item: dict, prediction: Any) -> dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    def gold_prediction(self, item: dict) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def empty_prediction(self, item: dict) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def aggregate(self, scores: list[dict[str, float]]) -> dict[str, float]:
        """Task-level metrics from per-item scores; the mean of each metric by default."""
        return {name: mean([s[name] for s in scores]) or 0.0 for name in self.metric_names}
