"""Function-call accuracy: does the model call the right tool with the right arguments?"""

from __future__ import annotations

import re
from collections import Counter

from polish_llm_bench.metrics import values as v
from polish_llm_bench.metrics.text import normalize

TEXT_STEM = 4
TEXT_THRESHOLD = 0.6
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HHMM = re.compile(r"^\d{2}:\d{2}$")


def _as_dict(call) -> dict:
    if isinstance(call, dict):
        return {"name": call.get("name"), "arguments": call.get("arguments") or {}}
    return {"name": call.name, "arguments": call.arguments or {}}


def _stems(text: str) -> list[str]:
    return [token[:TEXT_STEM] for token in normalize(text).split()]


def text_matches(prediction, gold: str) -> bool:
    """Free text matches when the F1 of 4-letter stems reaches 0.6: Polish inflects copied
    words ('podlej kwiaty' for 'podlać kwiaty', 'lekcję' for 'lekcja')."""
    if not isinstance(prediction, str):
        return False
    pred, ref = _stems(prediction), _stems(gold)
    if not pred or not ref:
        return False
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return False
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall) >= TEXT_THRESHOLD


def argument_matches(prediction, gold, rule: str) -> bool:
    if rule == "text":
        return text_matches(prediction, gold)
    if rule == "date":
        return v.parse_date(prediction) is not None and v.parse_date(prediction) == gold
    if rule == "time":
        return v.parse_time(prediction) is not None and v.parse_time(prediction) == gold
    if rule == "integer":
        return v.parse_integer(prediction) == gold
    if rule == "number":
        number = v.parse_number(prediction)
        return number is not None and v.numbers_equal(number, float(gold))
    return v.parse_text(prediction) == v.parse_text(gold)


def _rules(tool: dict) -> dict[str, str]:
    props = tool.get("parameters", {}).get("properties", {})
    return {name: spec.get("x-match", "exact") for name, spec in props.items()}


def _given(value) -> bool:
    return value is not None and value != "" and value != []


def call_correct(pred_calls: list, gold: dict | None, tools: dict[str, dict]) -> bool:
    """SPEC §4.5: one call, right name, every gold argument matching, no other argument."""
    calls = [_as_dict(c) for c in pred_calls or []]
    if gold is None:
        return not calls
    if len(calls) != 1 or calls[0]["name"] != gold["name"]:
        return False
    args = calls[0]["arguments"] if isinstance(calls[0]["arguments"], dict) else {}
    rules = _rules(tools[gold["name"]])
    for name, gold_value in gold["arguments"].items():
        if not argument_matches(args.get(name), gold_value, rules.get(name, "exact")):
            return False
    extra = [
        name for name, value in args.items() if name not in gold["arguments"] and _given(value)
    ]
    return not extra


def name_correct(pred_calls: list, gold: dict | None) -> bool:
    calls = [_as_dict(c) for c in pred_calls or []]
    if gold is None:
        return not calls
    return len(calls) == 1 and calls[0]["name"] == gold["name"]


def validate_arguments(arguments: dict, schema: dict) -> list[str]:
    """Check arguments against a tool's JSON Schema subset (types, enums, required, extras)."""
    errors = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in arguments:
            errors.append(f"missing required argument {name!r}")
    for name, value in arguments.items():
        spec = props.get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"unknown argument {name!r}")
            continue
        kind = spec.get("type")
        type_ok = {
            "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
        }.get(kind, True)
        if not type_ok:
            errors.append(f"{name!r} should be {kind}, got {value!r}")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{name!r}={value!r} not in {spec['enum']}")
        rule = spec.get("x-match")
        if rule == "date" and not (isinstance(value, str) and _ISO_DATE.match(value)):
            errors.append(f"{name!r} is not an ISO date: {value!r}")
        if rule == "time" and not (isinstance(value, str) and _HHMM.match(value)):
            errors.append(f"{name!r} is not HH:MM: {value!r}")
    return errors
