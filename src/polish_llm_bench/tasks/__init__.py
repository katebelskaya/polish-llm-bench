"""The four tasks."""

from __future__ import annotations

from pathlib import Path

from polish_llm_bench.tasks.base import Task
from polish_llm_bench.tasks.extraction import ExtractionTask
from polish_llm_bench.tasks.qa import QATask
from polish_llm_bench.tasks.summarization import SummarizationTask
from polish_llm_bench.tasks.tool_calling import ToolCallingTask

TASKS: dict[str, type[Task]] = {
    "qa": QATask,
    "summarization": SummarizationTask,
    "extraction": ExtractionTask,
    "tool_calling": ToolCallingTask,
}
TASK_NAMES = tuple(TASKS)


def get_task(name: str, root: Path | None = None) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; known: {', '.join(TASKS)}")
    return TASKS[name](root)
