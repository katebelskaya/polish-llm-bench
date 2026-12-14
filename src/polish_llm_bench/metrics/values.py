"""Parse the values models write into comparable Python values.

Shared by the extraction scorer and the tool-call matcher. Each parser returns `None` when the
input cannot be read as that type, which then counts as a wrong value.
"""

from __future__ import annotations

import datetime as dt
import re

from polish_llm_bench.metrics.text import normalize

_DMY = re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})$")
_HM = re.compile(r"^(\d{1,2})(?:[:.](\d{2}))?$")


def parse_date(value) -> str | None:
    """ISO 'YYYY-MM-DD' or 'DD.MM.YYYY' -> ISO string."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    try:
        return dt.date.fromisoformat(text[:10]).isoformat() if len(text) >= 10 else None
    except ValueError:
        pass
    m = _DMY.match(text)
    if m:
        day, month, year = (int(g) for g in m.groups())
        try:
            return dt.date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def parse_time(value) -> str | None:
    """'18:00', '18.00', '8:00', '8' -> 'HH:MM'."""
    if not isinstance(value, str):
        return None
    m = _HM.match(value.strip())
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    if hour > 23 or minute > 59:
        return None
    return f"{hour:02d}:{minute:02d}"


def parse_number(value) -> float | None:
    """40, 40.0, '40', '40,00', '2 800' -> float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
    text = re.sub(r"(zł|pln|m²|m2)$", "", text, flags=re.IGNORECASE)
    try:
        return float(text)
    except ValueError:
        return None


def parse_integer(value) -> int | None:
    number = parse_number(value)
    if number is None or number != int(number):
        return None
    return int(number)


def parse_boolean(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = normalize(value)
        if text in ("true", "tak", "yes"):
            return True
        if text in ("false", "nie", "no"):
            return False
    return None


def parse_text(value) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = normalize(str(value))
    return text or None


def numbers_equal(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01, 1e-6 * abs(b))
