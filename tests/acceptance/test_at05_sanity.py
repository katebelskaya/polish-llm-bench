"""AT-5: an oracle scores 1.0 on every primary metric; a model that returns nothing scores 0,
except on the tool-calling items whose correct behavior is to call no tool."""

from __future__ import annotations

import pytest

from polish_llm_bench.tasks import TASK_NAMES, get_task


@pytest.mark.parametrize("name", TASK_NAMES)
def test_at5_oracle_scores_one(name):
    task = get_task(name)
    scores = [task.score(item, task.gold_prediction(item)) for item in task.items()]
    assert task.aggregate(scores)[task.primary] == pytest.approx(1.0)


@pytest.mark.parametrize("name", TASK_NAMES)
def test_at5_empty_model(name):
    task = get_task(name)
    items = task.items()
    scores = [task.score(item, task.empty_prediction(item)) for item in items]
    result = task.aggregate(scores)[task.primary]
    if name == "tool_calling":
        no_call = sum(1 for item in items if item["gold"] is None)
        assert result == pytest.approx(no_call / len(items))
    else:
        assert result == pytest.approx(0.0)
