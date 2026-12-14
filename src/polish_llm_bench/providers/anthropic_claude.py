"""Claude through the Anthropic Messages API, on the Anthropic API or on Amazon Bedrock."""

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


class AnthropicProvider(Adapter):
    key = "anthropic"

    def build_kwargs(self, request: ChatRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens(request),
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": clean_schema(t.parameters),
                }
                for t in request.tools
            ]
        # Model-specific settings, e.g. {"output_config": {"effort": "medium"}}. Current Claude
        # models reject sampling parameters such as temperature, so none is set by default.
        kwargs.update(self.spec.params)
        return kwargs

    def call(self, request: ChatRequest) -> ChatResponse:
        message = self.client.messages.create(**self.build_kwargs(request))
        blocks = message.content or []
        text = "".join(b.text for b in blocks if getattr(b, "type", None) == "text")
        calls = [
            ToolCall(b.name, parse_arguments(b.input))
            for b in blocks
            if getattr(b, "type", None) == "tool_use"
        ]
        usage = message.usage
        return ChatResponse(
            text=text,
            tool_calls=calls,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            stop_reason=message.stop_reason,
        )

    def map_error(self, exc: Exception) -> ProviderError:
        name = type(exc).__name__
        if name in ("APITimeoutError", "APIConnectionError"):
            return RetryableError(f"{name}: {exc}")
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status_error(status, f"{name}: {exc}")
        return RequestError(f"{name}: {exc}")
