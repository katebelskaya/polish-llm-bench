"""AT-6: each adapter builds a valid request for its real SDK and parses a real SDK response.

OpenAI, Anthropic and Gemini clients talk to a loopback HTTP stub; the Bedrock client runs under
botocore's Stubber, which checks the request against the service model. No request leaves the
machine.
"""

from __future__ import annotations

import json

import pytest

from polish_llm_bench.config import ModelSpec
from polish_llm_bench.providers import build_provider
from polish_llm_bench.providers.base import (
    ChatRequest,
    FatalError,
    RequestError,
    RetryableError,
    ToolCall,
    ToolSpec,
)
from tests.stub_server import StubServer

WEATHER = ToolSpec(
    name="get_weather",
    description="Prognoza pogody dla miasta na dany dzień.",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "Miasto w mianowniku", "x-match": "exact"},
            "date": {"type": "string", "description": "Data RRRR-MM-DD", "x-match": "date"},
        },
        "required": ["city", "date"],
        "additionalProperties": False,
    },
)
TOOL_REQUEST = ChatRequest(
    system="Jesteś asystentem. Dzisiaj jest poniedziałek, 2 marca 2026 r. (2026-03-02).",
    user="Jaka będzie jutro pogoda w Krakowie?",
    tools=(WEATHER,),
    max_output_tokens=512,
)
TEXT_REQUEST = ChatRequest(
    system="Odpowiadaj krótko.", user="Stolica Polski?", max_output_tokens=64
)
EXPECTED_CALL = ToolCall("get_weather", {"city": "Kraków", "date": "2026-03-03"})


def _no_vendor_keys(obj) -> bool:
    return "x-match" not in json.dumps(obj)


OPENAI_TOOL = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1765000000,
    "model": "gpt-6.2-sol",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Kraków", "date": "2026-03-03"}',
                        },
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
}
OPENAI_REFUSAL = {
    **OPENAI_TOOL,
    "choices": [
        {
            "index": 0,
            "finish_reason": "content_filter",
            "message": {"role": "assistant", "content": None},
        }
    ],
}


def _openai_text(text: str) -> dict:
    return {
        **OPENAI_TOOL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
    }


def test_at6_openai_native_tools():
    pytest.importorskip("openai")
    with StubServer([(200, OPENAI_TOOL), (200, OPENAI_REFUSAL)]) as stub:
        spec = ModelSpec(name="gpt", provider="openai", model="gpt-6.2-sol")
        env = {"OPENAI_API_KEY": "test", "OPENAI_BASE_URL": stub.url + "/v1"}
        provider = build_provider(spec, offline=False, env=env)
        resp = provider.complete(TOOL_REQUEST)
        refusal = provider.complete(TEXT_REQUEST)
    sent = stub.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    body = sent["json"]
    assert body["model"] == "gpt-6.2-sol"
    assert body["messages"] == [
        {"role": "system", "content": TOOL_REQUEST.system},
        {"role": "user", "content": TOOL_REQUEST.user},
    ]
    assert body["max_completion_tokens"] == 512
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["name"] == "get_weather"
    assert _no_vendor_keys(body["tools"])
    assert resp.tool_calls == [EXPECTED_CALL]
    assert (resp.input_tokens, resp.output_tokens) == (120, 18)
    assert refusal.stop_reason == "refusal"


def test_at6_azure_openai_uses_v1_endpoint_and_deployment():
    pytest.importorskip("openai")
    with StubServer([(200, _openai_text("Warszawa"))]) as stub:
        spec = ModelSpec(
            name="gpt-azure", provider="azure_openai", model_env="AZURE_OPENAI_DEPLOYMENT"
        )
        env = {
            "AZURE_OPENAI_ENDPOINT": stub.url,
            "AZURE_OPENAI_API_KEY": "test",
            "AZURE_OPENAI_DEPLOYMENT": "my-gpt-deployment",
        }
        resp = build_provider(spec, offline=False, env=env).complete(TEXT_REQUEST)
    assert stub.requests[0]["path"] == "/openai/v1/chat/completions"
    assert stub.requests[0]["json"]["model"] == "my-gpt-deployment"
    assert resp.text == "Warszawa"


def test_at6_openai_compatible_prompt_tool_mode():
    pytest.importorskip("openai")
    reply = '{"tool": "get_weather", "arguments": {"city": "Kraków", "date": "2026-03-03"}}'
    with StubServer([(200, _openai_text(reply))]) as stub:
        spec = ModelSpec(
            name="bielik",
            provider="openai_compatible",
            model="speakleash/Bielik-11B-v3.2-Instruct",
            base_url_env="BIELIK_BASE_URL",
            api_key_env="BIELIK_API_KEY",
            tool_mode="prompt",
            token_param="max_tokens",
        )
        env = {"BIELIK_BASE_URL": stub.url + "/v1"}
        resp = build_provider(spec, offline=False, env=env).complete(TOOL_REQUEST)
    body = stub.requests[0]["json"]
    assert "tools" not in body
    assert "get_weather" in body["messages"][0]["content"]
    assert body["max_tokens"] == 512
    assert resp.tool_calls == [EXPECTED_CALL]


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, RetryableError), (500, RetryableError), (401, FatalError), (400, RequestError)],
)
def test_at6_openai_error_mapping(status, error):
    pytest.importorskip("openai")
    with StubServer([(status, {"error": {"message": "x", "type": "x"}})]) as stub:
        spec = ModelSpec(name="gpt", provider="openai", model="gpt-6.2-sol")
        env = {"OPENAI_API_KEY": "test", "OPENAI_BASE_URL": stub.url + "/v1"}
        with pytest.raises(error):
            build_provider(spec, offline=False, env=env).complete(TEXT_REQUEST)


ANTHROPIC_TOOL = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_weather",
            "input": {"city": "Kraków", "date": "2026-03-03"},
        },
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 150, "output_tokens": 40},
}
ANTHROPIC_REFUSAL = {
    **ANTHROPIC_TOOL,
    "content": [],
    "stop_reason": "refusal",
    "stop_details": {"type": "refusal", "category": None, "explanation": None},
}


def test_at6_anthropic_messages():
    pytest.importorskip("anthropic")
    with StubServer([(200, ANTHROPIC_TOOL), (200, ANTHROPIC_REFUSAL)]) as stub:
        spec = ModelSpec(
            name="claude",
            provider="anthropic",
            model="claude-opus-5-5",
            params={"output_config": {"effort": "medium"}},
        )
        env = {"ANTHROPIC_API_KEY": "test", "ANTHROPIC_BASE_URL": stub.url}
        provider = build_provider(spec, offline=False, env=env)
        resp = provider.complete(TOOL_REQUEST)
        refusal = provider.complete(TEXT_REQUEST)
    sent = stub.requests[0]
    assert sent["path"] == "/v1/messages"
    body = sent["json"]
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 512
    assert body["system"] == TOOL_REQUEST.system
    assert body["messages"] == [{"role": "user", "content": TOOL_REQUEST.user}]
    assert body["tools"][0]["name"] == "get_weather"
    assert body["tools"][0]["input_schema"]["required"] == ["city", "date"]
    assert _no_vendor_keys(body["tools"])
    assert body["output_config"] == {"effort": "medium"}
    assert "temperature" not in body
    assert resp.tool_calls == [EXPECTED_CALL]
    assert (resp.input_tokens, resp.output_tokens) == (150, 40)
    assert refusal.stop_reason == "refusal"


@pytest.mark.parametrize(
    ("status", "error"), [(429, RetryableError), (529, RetryableError), (401, FatalError)]
)
def test_at6_anthropic_error_mapping(status, error):
    pytest.importorskip("anthropic")
    payload = {"type": "error", "error": {"type": "x", "message": "x"}}
    with StubServer([(status, payload)]) as stub:
        spec = ModelSpec(name="claude", provider="anthropic", model="claude-opus-5-5")
        env = {"ANTHROPIC_API_KEY": "test", "ANTHROPIC_BASE_URL": stub.url}
        with pytest.raises(error):
            build_provider(spec, offline=False, env=env).complete(TEXT_REQUEST)


def test_at6_claude_on_bedrock_builds_mantle_client_without_requests():
    anthropic = pytest.importorskip("anthropic")
    spec = ModelSpec(name="claude-bedrock", provider="anthropic_bedrock", model="anthropic.x")
    env = {"AWS_REGION": "us-east-1", "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"}
    provider = build_provider(spec, offline=False, env=env)
    assert isinstance(provider.client, anthropic.AnthropicBedrockMantle)


GEMINI_TOOL = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "get_weather", "args": EXPECTED_CALL.arguments}}
                ],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 130,
        "candidatesTokenCount": 20,
        "thoughtsTokenCount": 50,
        "totalTokenCount": 200,
    },
    "modelVersion": "gemini-3.8-flash",
}
GEMINI_REFUSAL = {
    "candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "SAFETY"}],
    "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 10},
}


def _gemini_provider(stub_url: str):
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    from polish_llm_bench.providers.vertex_gemini import GeminiProvider

    # The Vertex client and the Gemini API client share generate_content and its JSON; the stub
    # stands in for the endpoint.
    client = genai.Client(api_key="test", http_options=types.HttpOptions(base_url=stub_url))
    spec = ModelSpec(name="gemini", provider="vertex", model="gemini-3.8-flash")
    return GeminiProvider(spec, client)


def test_at6_gemini_generate_content():
    with StubServer([(200, GEMINI_TOOL), (200, GEMINI_REFUSAL)]) as stub:
        provider = _gemini_provider(stub.url)
        resp = provider.complete(TOOL_REQUEST)
        refusal = provider.complete(TEXT_REQUEST)
    sent = stub.requests[0]
    assert sent["path"].endswith("models/gemini-3.8-flash:generateContent")
    body = sent["json"]
    assert body["contents"] == [{"role": "user", "parts": [{"text": TOOL_REQUEST.user}]}]
    assert body["systemInstruction"]["parts"][0]["text"] == TOOL_REQUEST.system
    assert body["generationConfig"]["maxOutputTokens"] == 512
    declaration = body["tools"][0]["functionDeclarations"][0]
    assert declaration["name"] == "get_weather"
    # The SDK sends the schema under its proto field name; the API's JSON mapping accepts both
    # spellings.
    schema = declaration.get("parametersJsonSchema") or declaration.get("parameters_json_schema")
    assert schema["required"] == ["city", "date"]
    assert _no_vendor_keys(body["tools"])
    assert resp.tool_calls == [EXPECTED_CALL]
    # thinking tokens are billed as output
    assert (resp.input_tokens, resp.output_tokens) == (130, 70)
    assert refusal.stop_reason == "refusal"


def test_at6_gemini_rate_limit_is_retryable():
    with StubServer([(429, {"error": {"code": 429, "message": "x", "status": "x"}})]) as stub:
        provider = _gemini_provider(stub.url)
        with pytest.raises(RetryableError):
            provider.complete(TEXT_REQUEST)


BEDROCK_TOOL = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "tu_1",
                        "name": "get_weather",
                        "input": EXPECTED_CALL.arguments,
                    }
                }
            ],
        }
    },
    "stopReason": "tool_use",
    "usage": {"inputTokens": 140, "outputTokens": 25, "totalTokens": 165},
    "metrics": {"latencyMs": 900},
}


def _bedrock(spec: ModelSpec):
    boto3 = pytest.importorskip("boto3")
    from polish_llm_bench.providers.bedrock_converse import BedrockConverseProvider

    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    return client, BedrockConverseProvider(spec, client)


LLAMA = ModelSpec(
    name="llama",
    provider="bedrock",
    model="us.meta.llama4-maverick-17b-instruct-v1:0",
    params={"temperature": 0.0},
)


def test_at6_bedrock_converse_request_validates_against_service_model():
    from botocore.stub import Stubber

    client, provider = _bedrock(LLAMA)
    expected = provider.build_kwargs(TOOL_REQUEST)
    assert expected["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"
    assert _no_vendor_keys(expected["toolConfig"])
    assert expected["inferenceConfig"] == {"maxTokens": 512, "temperature": 0.0}
    refusal = {**BEDROCK_TOOL, "stopReason": "guardrail_intervened"}
    refusal["output"] = {"message": {"role": "assistant", "content": [{"text": "..."}]}}
    with Stubber(client) as stubber:
        stubber.add_response("converse", BEDROCK_TOOL, expected)
        stubber.add_response("converse", refusal)
        resp = provider.complete(TOOL_REQUEST)
        blocked = provider.complete(TEXT_REQUEST)
    assert resp.tool_calls == [EXPECTED_CALL]
    assert (resp.input_tokens, resp.output_tokens) == (140, 25)
    assert blocked.stop_reason == "refusal"


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("ThrottlingException", RetryableError),
        ("ModelTimeoutException", RetryableError),
        ("AccessDeniedException", FatalError),
        ("ValidationException", RequestError),
    ],
)
def test_at6_bedrock_error_mapping(code, error):
    from botocore.stub import Stubber

    client, provider = _bedrock(LLAMA)
    with Stubber(client) as stubber:
        stubber.add_client_error("converse", service_error_code=code, http_status_code=400)
        with pytest.raises(error):
            provider.complete(TEXT_REQUEST)
