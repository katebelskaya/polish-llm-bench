"""OpenAI Chat Completions: GPT on OpenAI, on Azure OpenAI (v1 API), and Bielik or PLLuM on any
OpenAI-compatible server such as vLLM."""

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


class OpenAIChatProvider(Adapter):
    key = "openai"

    def build_kwargs(self, request: ChatRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
        }
        # Reasoning models take max_completion_tokens; vLLM servers take max_tokens.
        kwargs[self.spec.token_param or "max_completion_tokens"] = self.max_tokens(request)
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": clean_schema(t.parameters),
                    },
                }
                for t in request.tools
            ]
        kwargs.update(self.spec.params)
        return kwargs

    def call(self, request: ChatRequest) -> ChatResponse:
        response = self.client.chat.completions.create(**self.build_kwargs(request))
        return parse_chat_completion(response)

    def map_error(self, exc: Exception) -> ProviderError:
        name = type(exc).__name__
        if name in ("APITimeoutError", "APIConnectionError"):
            return RetryableError(f"{name}: {exc}")
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status_error(status, f"{name}: {exc}")
        return RequestError(f"{name}: {exc}")


def parse_chat_completion(response: Any) -> ChatResponse:
    choice = response.choices[0]
    message = choice.message
    calls = []
    for tool_call in getattr(message, "tool_calls", None) or []:
        function = getattr(tool_call, "function", None)
        if function is not None:
            calls.append(ToolCall(function.name, parse_arguments(function.arguments)))
    stop = choice.finish_reason
    if stop == "content_filter" or getattr(message, "refusal", None):
        stop = "refusal"
    usage = getattr(response, "usage", None)
    return ChatResponse(
        text=message.content or "",
        tool_calls=calls,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        stop_reason=stop,
    )
