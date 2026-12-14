"""Provider adapters behind one interface, plus the factory that builds live or offline clients."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from polish_llm_bench.config import ModelSpec, resolve_model
from polish_llm_bench.providers.anthropic_claude import AnthropicProvider
from polish_llm_bench.providers.base import Adapter
from polish_llm_bench.providers.bedrock_converse import BedrockConverseProvider
from polish_llm_bench.providers.heuristic import HeuristicProvider
from polish_llm_bench.providers.offline import OFFLINE_CLIENTS, VirtualClock
from polish_llm_bench.providers.openai_chat import OpenAIChatProvider
from polish_llm_bench.providers.vertex_gemini import GeminiProvider

ADAPTERS: dict[str, type[Adapter]] = {
    "vertex": GeminiProvider,
    "anthropic": AnthropicProvider,
    "anthropic_bedrock": AnthropicProvider,
    "openai": OpenAIChatProvider,
    "azure_openai": OpenAIChatProvider,
    "openai_compatible": OpenAIChatProvider,
    "bedrock": BedrockConverseProvider,
}
PROVIDERS = (*ADAPTERS, "heuristic")
TIMEOUT_S = 600


def make_live_client(spec: ModelSpec, env: Mapping[str, str]) -> Any:
    """Build the real SDK client for a model. SDKs are imported here, only for live runs."""
    kind = spec.provider
    if kind in ("openai", "azure_openai", "openai_compatible"):
        import openai

        if kind == "openai":
            key, base_url = env["OPENAI_API_KEY"], env.get("OPENAI_BASE_URL") or None
        elif kind == "azure_openai":
            key = env["AZURE_OPENAI_API_KEY"]
            base_url = env["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/"
        else:
            key = env.get(spec.api_key_env or "", "") or "EMPTY"
            base_url = env[spec.base_url_env or ""]
        return openai.OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=TIMEOUT_S)
    if kind == "anthropic":
        import anthropic

        return anthropic.Anthropic(
            api_key=env.get("ANTHROPIC_API_KEY") or None,
            base_url=env.get("ANTHROPIC_BASE_URL") or None,
            max_retries=0,
            timeout=TIMEOUT_S,
        )
    if kind == "anthropic_bedrock":
        import anthropic

        return anthropic.AnthropicBedrockMantle(
            aws_region=env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION"),
            aws_profile=env.get("AWS_PROFILE") or None,
            aws_access_key=env.get("AWS_ACCESS_KEY_ID") or None,
            aws_secret_key=env.get("AWS_SECRET_ACCESS_KEY") or None,
            aws_session_token=env.get("AWS_SESSION_TOKEN") or None,
            max_retries=0,
            timeout=TIMEOUT_S,
        )
    if kind == "vertex":
        from google import genai
        from google.genai import types

        return genai.Client(
            vertexai=True,
            project=env["GOOGLE_CLOUD_PROJECT"],
            location=env.get("GOOGLE_CLOUD_LOCATION") or "global",
            http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000),
        )
    if kind == "bedrock":
        import boto3
        from botocore.config import Config

        session = boto3.session.Session(
            aws_access_key_id=env.get("AWS_ACCESS_KEY_ID") or None,
            aws_secret_access_key=env.get("AWS_SECRET_ACCESS_KEY") or None,
            aws_session_token=env.get("AWS_SESSION_TOKEN") or None,
            profile_name=env.get("AWS_PROFILE") or None,
            region_name=env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION"),
        )
        config = Config(retries={"max_attempts": 1, "mode": "standard"}, read_timeout=TIMEOUT_S)
        return session.client("bedrock-runtime", config=config)
    raise ValueError(f"no live client for provider {kind!r}")


def build_provider(spec: ModelSpec, offline: bool, env: Mapping[str, str] | None = None):
    """An adapter for `spec`: an offline client in offline mode, the real SDK otherwise."""
    if spec.provider == "heuristic":
        return HeuristicProvider(spec)
    if spec.provider not in ADAPTERS:
        raise ValueError(f"unknown provider {spec.provider!r} for model {spec.name!r}")
    adapter = ADAPTERS[spec.provider]
    if offline:
        clock = VirtualClock()
        provider = adapter(
            spec, OFFLINE_CLIENTS[spec.provider](clock), model=spec.model or spec.name
        )
        provider.clock = clock.now
        return provider
    env = env or {}
    return adapter(spec, make_live_client(spec, env), model=resolve_model(spec, env))
