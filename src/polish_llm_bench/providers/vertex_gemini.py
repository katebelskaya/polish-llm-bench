"""Gemini on Vertex AI through the Google Gen AI SDK (`google-genai`)."""

from __future__ import annotations

from typing import Any

from polish_llm_bench.providers.base import (
    Adapter,
    ChatRequest,
    ChatResponse,
    ProviderError,
    RequestError,
    RetryableError,
    ToolCall,
    clean_schema,
    parse_arguments,
    status_error,
)

# Gemini reports a block as a finish reason, not an error, so these count as refusals.
REFUSAL_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


class GeminiProvider(Adapter):
    key = "vertex"

    def build_request(self, request: ChatRequest) -> tuple[list, dict[str, Any]]:
        contents = [{"role": "user", "parts": [{"text": request.user}]}]
        config: dict[str, Any] = {
            "system_instruction": request.system,
            "max_output_tokens": self.max_tokens(request),
        }
        if request.tools:
            declarations = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters_json_schema": clean_schema(t.parameters),
                }
                for t in request.tools
            ]
            config["tools"] = [{"function_declarations": declarations}]
            config["automatic_function_calling"] = {"disable": True}
        config.update(self.spec.params)
        return contents, config

    def call(self, request: ChatRequest) -> ChatResponse:
        contents, config = self.build_request(request)
        response = self.client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        return parse_generate_content(response)

    def map_error(self, exc: Exception) -> ProviderError:
        name = type(exc).__name__
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            return status_error(code, f"{name}: {exc}")
        if "Timeout" in name or "Connect" in name:
            return RetryableError(f"{name}: {exc}")
        return RequestError(f"{name}: {exc}")


def _value(enum_or_str: Any) -> Any:
    return getattr(enum_or_str, "value", enum_or_str)


def parse_generate_content(response: Any) -> ChatResponse:
    candidates = getattr(response, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    text = "".join(
        p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)
    )
    calls = [
        ToolCall(p.function_call.name, parse_arguments(p.function_call.args))
        for p in parts
        if getattr(p, "function_call", None)
    ]
    usage = getattr(response, "usage_metadata", None)
    output_tokens = None
    if usage is not None:
        # Thinking tokens are billed as output.
        output_tokens = (getattr(usage, "candidates_token_count", None) or 0) + (
            getattr(usage, "thoughts_token_count", None) or 0
        )
    finish = _value(getattr(candidate, "finish_reason", None))
    blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    if blocked or finish in REFUSAL_REASONS:
        stop = "refusal"
    else:
        stop = str(finish).lower() if finish else None
    return ChatResponse(
        text=text,
        tool_calls=calls,
        input_tokens=getattr(usage, "prompt_token_count", None),
        output_tokens=output_tokens,
        stop_reason=stop,
    )
