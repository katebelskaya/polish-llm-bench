"""Field-level precision, recall and F1 for structured extraction."""

from __future__ import annotations

from dataclasses import dataclass

from polish_llm_bench.metrics import values as v


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)


def normalize_value(value, field_type: str):
    """A comparable form of `value` for its schema type, or None if it is absent or unreadable."""
    if value is None:
        return None
    if field_type == "date":
        return v.parse_date(value)
    if field_type == "time":
        return v.parse_time(value)
    if field_type == "number":
        return v.parse_number(value)
    if field_type == "integer":
        return v.parse_integer(value)
    if field_type == "boolean":
        return v.parse_boolean(value)
    # Text-like types compare after normalization, so case and punctuation are not errors.
    return v.parse_text(value)


def _equal(a, b, field_type: str) -> bool:
    if field_type == "number":
        return v.numbers_equal(a, b)
    return a == b


def _present(value) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def compare_fields(prediction: dict, gold: dict, fields: dict) -> Counts:
    """Count true positives, false positives and false negatives over one document.

    `fields` maps a field name to its schema entry ({"type": ...}). A wrong non-null value
    counts as both a false positive and a false negative.
    """
    tp = fp = fn = 0
    prediction = prediction if isinstance(prediction, dict) else {}
    for name, spec in fields.items():
        kind = spec["type"]
        gold_value = gold.get(name)
        raw = prediction.get(name)
        if gold_value is None:
            if _present(raw):
                fp += 1
            continue
        if not _present(raw):
            fn += 1
            continue
        pred_norm = normalize_value(raw, kind)
        gold_norm = normalize_value(gold_value, kind)
        if pred_norm is not None and _equal(pred_norm, gold_norm, kind):
            tp += 1
        else:
            fp += 1
            fn += 1
    return Counts(tp, fp, fn)


def f1_from_counts(counts: Counts) -> float:
    if counts.tp == 0:
        return 1.0 if counts.fp == counts.fn == 0 else 0.0
    precision = counts.tp / (counts.tp + counts.fp)
    recall = counts.tp / (counts.tp + counts.fn)
    return 2 * precision * recall / (precision + recall)


def micro_f1(counts: list[Counts]) -> float:
    total = Counts()
    for c in counts:
        total = total + c
    return f1_from_counts(total)
