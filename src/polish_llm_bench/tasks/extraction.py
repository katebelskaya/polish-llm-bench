"""Structured extraction from synthetic Polish documents: field-level micro F1."""

from __future__ import annotations

import json

from polish_llm_bench.metrics.fields import Counts, compare_fields, f1_from_counts
from polish_llm_bench.prompts import EXTRACTION_SYSTEM, EXTRACTION_USER, schema_lines
from polish_llm_bench.providers.base import ChatRequest, ChatResponse, extract_json_object
from polish_llm_bench.tasks.base import Task


class ExtractionTask(Task):
    name = "extraction"
    primary = "f1"
    metric_names = ("f1", "precision", "recall")
    max_output_tokens = 1024

    @property
    def schemas(self) -> dict:
        path = self.data_dir / "extraction" / "schemas.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def build_request(self, item: dict) -> ChatRequest:
        schema = self.schemas[item["doc_type"]]
        user = EXTRACTION_USER.format(
            kind=schema["description"],
            schema=schema_lines(schema["fields"]),
            document=item["document"],
        )
        return ChatRequest(
            system=EXTRACTION_SYSTEM, user=user, max_output_tokens=self.max_output_tokens
        )

    def parse(self, item: dict, response: ChatResponse) -> dict:
        return extract_json_object(response.text) or {}

    def score(self, item: dict, prediction: dict) -> dict[str, float]:
        fields = self.schemas[item["doc_type"]]["fields"]
        counts = compare_fields(prediction, item["gold"], fields)
        return {
            "tp": counts.tp,
            "fp": counts.fp,
            "fn": counts.fn,
            "item_f1": f1_from_counts(counts),
        }

    def aggregate(self, scores: list[dict[str, float]]) -> dict[str, float]:
        """Micro-averaged over every field of every document."""
        total = Counts(
            tp=sum(int(s["tp"]) for s in scores),
            fp=sum(int(s["fp"]) for s in scores),
            fn=sum(int(s["fn"]) for s in scores),
        )
        precision = total.tp / (total.tp + total.fp) if total.tp + total.fp else 0.0
        recall = total.tp / (total.tp + total.fn) if total.tp + total.fn else 0.0
        return {"f1": f1_from_counts(total), "precision": precision, "recall": recall}

    def gold_prediction(self, item: dict) -> dict:
        return dict(item["gold"])

    def empty_prediction(self, item: dict) -> dict:
        return {}
