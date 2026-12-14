"""Offline SDK clients, one per provider.

Each offline client has the method the adapter calls (`chat.completions.create`, `messages.create`,
`models.generate_content`, `converse`). It decodes the SDK-shaped request back into a prompt,
answers with the heuristic baseline, and returns an SDK-shaped response, so the adapter's own
request-building and response-parsing code runs. Token counts are estimates (characters / 4)
and latency is simulated from a seed derived from the prompt; it never depends on the model's
name, so models that receive the same prompt get the same latency.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from types import SimpleNamespace as NS
from typing import Any

from polish_llm_bench.providers import heuristic
from polish_llm_bench.providers.base import ToolCall, ToolSpec


def estimate_tokens(*texts: str) -> int:
    return max(1, round(sum(len(t) for t in texts) / 4))


def simulated_latency(prompt: str, output_tokens: int) -> float:
    """A plausible-looking, deterministic latency: 0.4 s + 12 ms per output token, with a
    log-normal jitter seeded by the prompt. It says nothing about any real model."""
    seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], 16)
    jitter = math.exp(random.Random(seed).gauss(0.0, 0.25))
    return round((0.4 + 0.012 * output_tokens) * jitter, 4)


class VirtualClock:
    """A per-thread clock that only moves when an offline call 'takes' time."""

    def __init__(self):
        self._local = threading.local()

    def now(self) -> float:
        return getattr(self._local, "t", 0.0)

    def advance(self, seconds: float) -> None:
        self._local.t = self.now() + seconds


class _OfflineClient:
    def __init__(self, clock: VirtualClock):
        self.clock = clock

    def _answer(self, system: str, user: str, tools: list[ToolSpec], raw_tools: Any):
        text, calls = heuristic.answer(system, user, tools or None)
        output = text + json.dumps([c.arguments for c in calls], ensure_ascii=False)
        input_tokens = estimate_tokens(
            system, user, json.dumps(raw_tools or [], ensure_ascii=False)
        )
        output_tokens = estimate_tokens(output)
        self.clock.advance(simulated_latency(system + user, output_tokens))
        return text, calls, input_tokens, output_tokens


class OfflineOpenAI(_OfflineClient):
    """`client.chat.completions.create(**kwargs)` with OpenAI-shaped objects."""

    def __init__(self, clock: VirtualClock):
        super().__init__(clock)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        messages = kwargs["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(m["content"] for m in messages if m["role"] == "user")
        raw_tools = kwargs.get("tools") or []
        tools = [
            ToolSpec(
                t["function"]["name"],
                t["function"].get("description", ""),
                t["function"]["parameters"],
            )
            for t in raw_tools
        ]
        text, calls, n_in, n_out = self._answer(system, user, tools, raw_tools)
        tool_calls = [
            NS(
                id=f"call_{i}",
                type="function",
                function=NS(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False)),
            )
            for i, c in enumerate(calls)
        ]
        message = NS(
            role="assistant", content=text or None, refusal=None, tool_calls=tool_calls or None
        )
        choice = NS(index=0, finish_reason="tool_calls" if calls else "stop", message=message)
        usage = NS(prompt_tokens=n_in, completion_tokens=n_out, total_tokens=n_in + n_out)
        return NS(id="chatcmpl-offline", model=kwargs["model"], choices=[choice], usage=usage)


class OfflineAnthropic(_OfflineClient):
    """`client.messages.create(**kwargs)` with Anthropic-shaped objects."""

    def __init__(self, clock: VirtualClock):
        super().__init__(clock)
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        user = kwargs["messages"][0]["content"]
        raw_tools = kwargs.get("tools") or []
        tools = [
            ToolSpec(t["name"], t.get("description", ""), t["input_schema"]) for t in raw_tools
        ]
        text, calls, n_in, n_out = self._answer(kwargs.get("system", ""), user, tools, raw_tools)
        content = [NS(type="text", text=text)] if text else []
        content += [
            NS(type="tool_use", id=f"toolu_{i}", name=c.name, input=c.arguments)
            for i, c in enumerate(calls)
        ]
        return NS(
            id="msg_offline",
            model=kwargs["model"],
            content=content,
            stop_reason="tool_use" if calls else "end_turn",
            usage=NS(input_tokens=n_in, output_tokens=n_out),
        )


class OfflineGenAI(_OfflineClient):
    """`client.models.generate_content(model=, contents=, config=)` with google-genai shapes."""

    def __init__(self, clock: VirtualClock):
        super().__init__(clock)
        self.models = NS(generate_content=self._generate)

    def _generate(self, model: str, contents: list, config: dict):
        user = "\n".join(p["text"] for c in contents for p in c["parts"] if "text" in p)
        declarations = [d for t in config.get("tools") or [] for d in t["function_declarations"]]
        tools = [
            ToolSpec(d["name"], d.get("description", ""), d["parameters_json_schema"])
            for d in declarations
        ]
        system = config.get("system_instruction", "")
        text, calls, n_in, n_out = self._answer(system, user, tools, declarations)
        parts = [NS(text=text, function_call=None, thought=None)] if text else []
        parts += [
            NS(text=None, function_call=NS(name=c.name, args=c.arguments), thought=None)
            for c in calls
        ]
        candidate = NS(content=NS(role="model", parts=parts), finish_reason="STOP")
        usage = NS(prompt_token_count=n_in, candidates_token_count=n_out, thoughts_token_count=None)
        return NS(candidates=[candidate], usage_metadata=usage, prompt_feedback=None)


class OfflineBedrock(_OfflineClient):
    """`client.converse(**kwargs)` with Bedrock Converse dictionaries."""

    def converse(self, **kwargs):
        system = "\n".join(block["text"] for block in kwargs.get("system", []))
        user = "\n".join(b["text"] for m in kwargs["messages"] for b in m["content"] if "text" in b)
        raw_tools = (kwargs.get("toolConfig") or {}).get("tools") or []
        tools = [
            ToolSpec(
                t["toolSpec"]["name"],
                t["toolSpec"].get("description", ""),
                t["toolSpec"]["inputSchema"]["json"],
            )
            for t in raw_tools
        ]
        text, calls, n_in, n_out = self._answer(system, user, tools, raw_tools)
        content: list[dict] = [{"text": text}] if text else []
        content += [
            {"toolUse": {"toolUseId": f"tu_{i}", "name": c.name, "input": c.arguments}}
            for i, c in enumerate(calls)
        ]
        return {
            "output": {"message": {"role": "assistant", "content": content}},
            "stopReason": "tool_use" if calls else "end_turn",
            "usage": {"inputTokens": n_in, "outputTokens": n_out, "totalTokens": n_in + n_out},
        }


OFFLINE_CLIENTS = {
    "openai": OfflineOpenAI,
    "azure_openai": OfflineOpenAI,
    "openai_compatible": OfflineOpenAI,
    "anthropic": OfflineAnthropic,
    "anthropic_bedrock": OfflineAnthropic,
    "vertex": OfflineGenAI,
    "bedrock": OfflineBedrock,
}

__all__ = ["OFFLINE_CLIENTS", "ToolCall", "VirtualClock", "estimate_tokens", "simulated_latency"]
