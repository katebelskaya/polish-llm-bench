"""Tool calling from Polish requests: function-call accuracy against gold calls."""

from __future__ import annotations

import datetime as dt
import json

from polish_llm_bench.data.polish import today_sentence
from polish_llm_bench.metrics.toolcalls import call_correct, name_correct
from polish_llm_bench.prompts import TOOLS_SYSTEM
from polish_llm_bench.providers.base import ChatRequest, ChatResponse, ToolSpec
from polish_llm_bench.tasks.base import Task


class ToolCallingTask(Task):
    name = "tool_calling"
    primary = "accuracy"
    metric_names = ("accuracy", "name_accuracy")
    max_output_tokens = 1024

    @property
    def tools(self) -> list[dict]:
        path = self.data_dir / "tool_calling" / "tools.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def build_request(self, item: dict) -> ChatRequest:
        today = dt.date.fromisoformat(item["today"])
        specs = tuple(ToolSpec(t["name"], t["description"], t["parameters"]) for t in self.tools)
        return ChatRequest(
            system=TOOLS_SYSTEM.format(today=today_sentence(today)),
            user=item["request"],
            tools=specs,
            max_output_tokens=self.max_output_tokens,
        )

    def parse(self, item: dict, response: ChatResponse) -> list[dict]:
        return [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls]

    def score(self, item: dict, prediction: list[dict]) -> dict[str, float]:
        tools = {t["name"]: t for t in self.tools}
        return {
            "accuracy": float(call_correct(prediction, item["gold"], tools)),
            "name_accuracy": float(name_correct(prediction, item["gold"])),
        }

    def gold_prediction(self, item: dict) -> list[dict]:
        return [item["gold"]] if item["gold"] else []

    def empty_prediction(self, item: dict) -> list[dict]:
        return []
