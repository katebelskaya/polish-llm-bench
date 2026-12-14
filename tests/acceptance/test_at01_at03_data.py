"""AT-1 (checksums and counts) and AT-3 (every item is well-formed)."""

from __future__ import annotations

import datetime as dt
import json
import re

import pytest

from polish_llm_bench.data import manifest
from polish_llm_bench.metrics.toolcalls import validate_arguments
from polish_llm_bench.tasks import get_task


def test_at1_manifest_verifies(root):
    assert manifest.verify(root) == []


def test_at1_counts(root):
    assert manifest.EXPECTED_COUNTS == {
        "qa": 50,
        "summarization": 20,
        "extraction": 40,
        "tool_calling": 60,
    }
    for name, expected in manifest.EXPECTED_COUNTS.items():
        items = get_task(name).items()
        assert len(items) == expected
        ids = [item["id"] for item in items]
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}"


def test_at1_verify_catches_a_changed_file(root, tmp_path):
    import shutil

    copy = tmp_path / "repo"
    shutil.copytree(root / "data", copy / "data")
    target = copy / "data" / manifest.TASK_FILES["qa"]
    target.write_bytes(target.read_bytes().replace(b"?", b"!", 1))
    problems = manifest.verify(copy)
    assert any("qa" in p for p in problems)


def test_at3_qa_answers_occur_in_context():
    for item in get_task("qa").items():
        assert item["answers"], item["id"]
        assert item["answers"][0] in item["context"], item["id"]
        assert item["question"].strip().endswith("?") or len(item["question"].split()) >= 3


def test_at3_summarization_items():
    for item in get_task("summarization").items():
        assert len(item["document"].split()) > len(item["reference"].split())
        assert item["reference_words"] == len(item["reference"].split())
        assert "DOKUMENT GŁÓWNY" not in item["reference"]


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^\d{2}:\d{2}$")


def _fits(value, field: dict) -> bool:
    kind = field["type"]
    if value is None:
        return True
    if kind == "date":
        return bool(_ISO_DATE.match(value)) and dt.date.fromisoformat(value) is not None
    if kind == "time":
        return bool(_TIME.match(value))
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "enum":
        return value in field["values"]
    return isinstance(value, str) and value.strip() == value and value != ""


def test_at3_extraction_gold_fits_schema():
    task = get_task("extraction")
    for item in task.items():
        schema = task.schemas[item["doc_type"]]
        assert set(item["gold"]) == set(schema["fields"]), item["id"]
        for name, value in item["gold"].items():
            assert _fits(value, schema["fields"][name]), (item["id"], name, value)


def test_at3_tool_calls_validate_against_tools():
    task = get_task("tool_calling")
    tools = {t["name"]: t for t in task.tools}
    assert len(tools) == 8
    no_call = 0
    for item in task.items():
        dt.date.fromisoformat(item["today"])
        gold = item["gold"]
        if gold is None:
            no_call += 1
            continue
        assert gold["name"] in tools, item["id"]
        errors = validate_arguments(gold["arguments"], tools[gold["name"]]["parameters"])
        assert errors == [], (item["id"], errors)
    assert 0 < no_call < 60


@pytest.mark.parametrize("name", ["extraction", "tool_calling"])
def test_at3_synthetic_text_has_no_contact_data(name):
    """Fictional data only: e-mail addresses use the reserved .example domain, no phone numbers."""
    for item in get_task(name).items():
        text = json.dumps(item, ensure_ascii=False)
        for email in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text):
            assert email.endswith(".example"), email
        assert not re.search(r"\+48[\s\d]{9,}", text)
