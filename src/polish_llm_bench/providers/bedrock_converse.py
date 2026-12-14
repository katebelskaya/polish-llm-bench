"""Llama and Mistral on Amazon Bedrock through the Converse API (`boto3`)."""

from __future__ import annotations

from typing import Any

from polish_llm_bench.providers.base import (
    Adapter,
    ChatRequest,
    ChatResponse,
    FatalError,
    ProviderError,
    RequestError,
    RetryableError,
    ToolCall,
    clean_schema,
    parse_arguments,
)

INFERENCE_KEYS = {
    "temperature": "temperature",
    "top_p": "topP",
    "topP": "topP",
    "stop_sequences": "stopSequences",
}
RETRYABLE_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "ModelNotReadyException",
    "InternalServerException",
}
FATAL_CODES = {
    "AccessDeniedException",
    "UnrecognizedClientException",
    "ResourceNotFoundException",
    "ExpiredTokenException",
    "InvalidSignatureException",
}
REFUSAL_STOPS = {"guardrail_intervened", "content_filtered"}


class BedrockConverseProvider(Adapter):
    key = "bedrock"

    def build_kwargs(self, request: ChatRequest) -> dict[str, Any]:
        inference: dict[str, Any] = {"maxTokens": self.max_tokens(request)}
        extra: dict[str, Any] = {}
        for key, value in self.spec.params.items():
            if key in INFERENCE_KEYS:
                inference[INFERENCE_KEYS[key]] = value
            else:
                extra[key] = value
        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "system": [{"text": request.system}],
            "messages": [{"role": "user", "content": [{"text": request.user}]}],
            "inferenceConfig": inference,
        }
        if request.tools:
            kwargs["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": t.name,
                            "description": t.description,
                            "inputSchema": {"json": clean_schema(t.parameters)},
                        }
                    }
                    for t in request.tools
                ]
            }
        if extra:
            kwargs["additionalModelRequestFields"] = extra
        return kwargs

    def call(self, request: ChatRequest) -> ChatResponse:
        response = self.client.converse(**self.build_kwargs(request))
        content = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(block["text"] for block in content if "text" in block)
        calls = [
            ToolCall(block["toolUse"]["name"], parse_arguments(block["toolUse"].get("input")))
            for block in content
            if "toolUse" in block
        ]
        usage = response.get("usage", {})
        stop = response.get("stopReason")
        return ChatResponse(
            text=text,
            tool_calls=calls,
            input_tokens=usage.get("inputTokens"),
            output_tokens=usage.get("outputTokens"),
            stop_reason="refusal" if stop in REFUSAL_STOPS else stop,
        )

    def map_error(self, exc: Exception) -> ProviderError:
        name = type(exc).__name__
        # botocore raises ClientError or a modeled subclass of it (ThrottlingException, ...).
        response = getattr(exc, "response", None)
        code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
        if code in RETRYABLE_CODES:
            return RetryableError(f"{code}: {exc}")
        if code in FATAL_CODES or name in ("NoCredentialsError", "NoRegionError"):
            return FatalError(f"{code or name}: {exc}")
        if any(part in name for part in ("Timeout", "EndpointConnection", "ConnectionClosed")):
            return RetryableError(f"{name}: {exc}")
        return RequestError(f"{code or name}: {exc}")
