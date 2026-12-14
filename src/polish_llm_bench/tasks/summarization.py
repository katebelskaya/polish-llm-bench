"""Summaries of EU acts (EUR-Lex-Sum, Polish): ROUGE-L and chrF against the official summary."""

from __future__ import annotations

from polish_llm_bench.metrics.text import chrf, rouge_l
from polish_llm_bench.prompts import SUMMARY_SYSTEM, SUMMARY_USER
from polish_llm_bench.providers.base import ChatRequest, ChatResponse
from polish_llm_bench.tasks.base import Task


def target_words(reference_words: int) -> int:
    """The length asked for: the reference length rounded to 50 words, so length alone does
    not decide the score."""
    return max(100, round(reference_words / 50) * 50)


class SummarizationTask(Task):
    name = "summarization"
    primary = "rouge_l"
    metric_names = ("rouge_l", "chrf")
    max_output_tokens = 4096

    def build_request(self, item: dict) -> ChatRequest:
        user = SUMMARY_USER.format(
            words=target_words(item["reference_words"]), document=item["document"]
        )
        return ChatRequest(
            system=SUMMARY_SYSTEM, user=user, max_output_tokens=self.max_output_tokens
        )

    def parse(self, item: dict, response: ChatResponse) -> str:
        return (response.text or "").strip()

    def score(self, item: dict, prediction: str) -> dict[str, float]:
        return {
            "rouge_l": rouge_l(prediction, item["reference"]),
            "chrf": chrf(prediction, item["reference"]),
        }

    def gold_prediction(self, item: dict) -> str:
        return item["reference"]

    def empty_prediction(self, item: dict) -> str:
        return ""
