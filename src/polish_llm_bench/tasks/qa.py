"""Reading comprehension on PoQuAD: exact match and token F1."""

from __future__ import annotations

import re

from polish_llm_bench.metrics.text import exact_match, token_f1
from polish_llm_bench.prompts import QA_SYSTEM, QA_USER
from polish_llm_bench.providers.base import ChatRequest, ChatResponse
from polish_llm_bench.tasks.base import Task


class QATask(Task):
    name = "qa"
    primary = "f1"
    metric_names = ("em", "f1")
    max_output_tokens = 512

    def build_request(self, item: dict) -> ChatRequest:
        user = QA_USER.format(context=item["context"], question=item["question"])
        return ChatRequest(system=QA_SYSTEM, user=user, max_output_tokens=self.max_output_tokens)

    def parse(self, item: dict, response: ChatResponse) -> str:
        lines = [
            line.strip() for line in (response.text or "").strip().splitlines() if line.strip()
        ]
        text = lines[0] if lines else ""
        text = re.sub(r"^(odpowiedź|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
        return text.strip().strip("„”\"'").rstrip(".").strip()

    def score(self, item: dict, prediction: str) -> dict[str, float]:
        return {
            "em": exact_match(prediction, item["answers"]),
            "f1": token_f1(prediction, item["answers"]),
        }

    def gold_prediction(self, item: dict) -> str:
        return item["answers"][0]

    def empty_prediction(self, item: dict) -> str:
        return ""
