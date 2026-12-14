"""Tools described in the prompt (for servers without native tool calling)."""

from __future__ import annotations

from polish_llm_bench.prompts import PROMPT_TOOLS_HEADER
from polish_llm_bench.providers.base import (
    ChatRequest,
    ToolCall,
    ToolSpec,
    clean_schema,
    extract_json_object,
    parse_prompted_tools,
    with_prompted_tools,
)

TOOL = ToolSpec(
    "get_air_quality",
    "Jakość powietrza w mieście.",
    {"type": "object", "properties": {"city": {"type": "string", "x-match": "exact"}}},
)


def test_prompted_request_moves_tools_into_the_system_prompt():
    request = with_prompted_tools(ChatRequest(system="S", user="U", tools=(TOOL,)))
    assert request.tools is None
    assert PROMPT_TOOLS_HEADER in request.system
    assert "get_air_quality" in request.system
    assert "x-match" not in request.system


def test_parse_prompted_replies():
    reply = (
        'Oto wywołanie:\n```json\n{"tool": "get_air_quality", "arguments": {"city": "Łódź"}}\n```'
    )
    assert parse_prompted_tools(reply) == ("", [ToolCall("get_air_quality", {"city": "Łódź"})])
    assert parse_prompted_tools('{"tool": null, "reply": "Podaj miasto."}') == ("Podaj miasto.", [])
    assert parse_prompted_tools("zwykły tekst") == ("zwykły tekst", [])


def test_extract_json_object_and_clean_schema():
    assert extract_json_object('przed {"a": {"b": 1}} po') == {"a": {"b": 1}}
    assert extract_json_object("brak") is None
    assert clean_schema({"x-match": "date", "type": "string", "items": [{"x-y": 1}]}) == {
        "type": "string",
        "items": [{}],
    }
