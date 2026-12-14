"""The provider-neutral request and response, errors, and helpers shared by the adapters."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from polish_llm_bench.prompts import PROMPT_TOOLS_HEADER, PROMPT_TOOLS_INSTRUCTION

if TYPE_CHECKING:
    from polish_llm_bench.config import ModelSpec


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ChatRequest:
    system: str
    user: str
    tools: tuple[ToolSpec, ...] | None = None
    max_output_tokens: int = 1024


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class ChatResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None


class ProviderError(Exception):
    """Base class for adapter errors."""


class RetryableError(ProviderError):
    """Rate limits, timeouts, overload, 5xx: try again later."""


class FatalError(ProviderError):
    """Authentication, permission or unknown model: stop this model."""


class RequestError(ProviderError):
    """This one request failed (for example a 400); record it and move on."""


def clean_schema(schema: Any) -> Any:
    """Drop this repository's `x-...` keys before a schema goes to a provider."""
    if isinstance(schema, dict):
        return {k: clean_schema(v) for k, v in schema.items() if not k.startswith("x-")}
    if isinstance(schema, list):
        return [clean_schema(v) for v in schema]
    return schema


def with_prompted_tools(request: ChatRequest) -> ChatRequest:
    """Describe the tools in the system prompt instead of the API's tool field."""
    tools = [
        {"name": t.name, "description": t.description, "parameters": clean_schema(t.parameters)}
        for t in request.tools or ()
    ]
    system = (
        f"{request.system}\n\n{PROMPT_TOOLS_HEADER}\n"
        f"{json.dumps(tools, ensure_ascii=False)}\n\n{PROMPT_TOOLS_INSTRUCTION}"
    )
    return replace(request, system=system, tools=None)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json_object(text: str) -> dict | None:
    """The earliest JSON object in a reply, with or without code fences around it."""
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    decoder = json.JSONDecoder()
    for start in [i for i, ch in enumerate(cleaned) if ch == "{"]:
        try:
            obj, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_prompted_tools(text: str) -> tuple[str, list[ToolCall]]:
    """Read a `{"tool": ..., "arguments": ...}` reply back into tool calls."""
    obj = extract_json_object(text)
    if not obj or "tool" not in obj:
        return text, []
    name = obj.get("tool")
    if not name:
        return str(obj.get("reply", "")), []
    args = obj.get("arguments")
    return "", [ToolCall(str(name), args if isinstance(args, dict) else {})]


def parse_arguments(raw: Any) -> dict:
    """Tool arguments arrive as a dict or a JSON string; anything unreadable stays visible."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            value = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {"__unparsed__": raw}
        return value if isinstance(value, dict) else {"__unparsed__": raw}
    return {}


class Adapter:
    """Common flow for SDK-backed adapters: build the request, call, parse, map errors."""

    key = "base"

    def __init__(self, spec: ModelSpec, client: Any, model: str | None = None):
        self.spec = spec
        self.client = client
        self.model = model or spec.model or spec.name
        self.clock = time.perf_counter

    def max_tokens(self, request: ChatRequest) -> int:
        return self.spec.max_output_tokens or request.max_output_tokens

    def complete(self, request: ChatRequest) -> ChatResponse:
        prompted = self.spec.tool_mode == "prompt" and bool(request.tools)
        sent = with_prompted_tools(request) if prompted else request
        try:
            response = self.call(sent)
        except ProviderError:
            raise
        except Exception as exc:
            raise self.map_error(exc) from exc
        if prompted:
            text, calls = parse_prompted_tools(response.text)
            response = replace(response, text=text, tool_calls=calls)
        return response

    def call(self, request: ChatRequest) -> ChatResponse:  # pragma: no cover - abstract
        raise NotImplementedError

    def map_error(self, exc: Exception) -> ProviderError:
        return RequestError(f"{type(exc).__name__}: {exc}")


def status_error(status: int | None, message: str) -> ProviderError:
    """Map an HTTP status to the error kinds above."""
    if status in (408, 409, 425, 429) or (status is not None and status >= 500):
        return RetryableError(message)
    if status in (401, 403, 404):
        return FatalError(message)
    return RequestError(message)
