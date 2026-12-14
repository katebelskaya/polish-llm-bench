"""Token prices (`configs/pricing.yaml`) and the cost of a request."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import yaml

from polish_llm_bench.paths import configs_dir


@dataclass(frozen=True)
class Period:
    input: float
    output: float
    until: dt.date | None = None


@dataclass(frozen=True)
class Pricing:
    prices: dict[str, list[Period]]
    per_tokens: int = 1_000_000

    def rate(self, key: str | None, on: dt.date) -> Period | None:
        for period in self.prices.get(key or "", []):
            if period.until is None or on <= period.until:
                return period
        return None

    def cost(
        self, key: str | None, input_tokens: int | None, output_tokens: int | None, on: dt.date
    ) -> float | None:
        """USD for one request, or None when the price or the token counts are unknown."""
        period = self.rate(key, on)
        if period is None or input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * period.input + output_tokens * period.output) / self.per_tokens


def _as_date(value) -> dt.date | None:
    if value is None or isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def load_pricing(path: Path | None = None) -> Pricing:
    path = path or configs_dir() / "pricing.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    prices = {
        key: [
            Period(float(p["input"]), float(p["output"]), _as_date(p.get("until")))
            for p in entry["periods"]
        ]
        for key, entry in raw["prices"].items()
    }
    return Pricing(prices=prices, per_tokens=int(raw.get("per_tokens", 1_000_000)))
