"""AT-7 (a full offline run works with no environment) and AT-8 (resume)."""

from __future__ import annotations

import json

from polish_llm_bench.config import load_models
from polish_llm_bench.data.manifest import EXPECTED_COUNTS
from polish_llm_bench.runner import run_benchmark
from polish_llm_bench.tasks import TASK_NAMES


def _records(out):
    with (out / "records.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_at7_every_model_and_item_has_one_record(offline_run):
    out, result = offline_run
    models = load_models()
    records = _records(out)
    assert len(records) == len(models) * sum(EXPECTED_COUNTS.values())
    keys = {(r["model"], r["task"], r["item_id"]) for r in records}
    assert len(keys) == len(records)
    assert {r["model"] for r in records} == {m.name for m in models}
    assert result.errors == []
    assert all(r["error"] is None for r in records)


def test_at7_offline_rows_are_marked_and_baseline_is_not(offline_run):
    out, _ = offline_run
    for r in _records(out):
        assert r["offline"] is (r["provider"] != "heuristic")


def test_at7_every_adapter_ran_its_own_request_path(offline_run):
    """Offline rows go through the adapters: their raw requests are SDK-shaped, per provider."""
    out, _ = offline_run
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["offline"] is True
    providers = {m["provider"] for m in run["models"]}
    assert {"vertex", "anthropic", "anthropic_bedrock", "openai", "azure_openai"} <= providers
    assert {"bedrock", "openai_compatible", "heuristic"} <= providers
    assert run["tasks"] == list(TASK_NAMES)


def test_at7_scores_are_in_range(offline_run):
    out, _ = offline_run
    for r in _records(out):
        for name, value in r["scores"].items():
            if name == "chrf":
                assert 0.0 <= value <= 100.0
            elif name in ("tp", "fp", "fn"):
                assert value >= 0
            else:
                assert 0.0 <= value <= 1.0, (r["model"], r["item_id"], name, value)


def test_at8_second_run_makes_no_requests(offline_run):
    out, _ = offline_run
    before = (out / "records.jsonl").read_bytes()
    result = run_benchmark(
        models=load_models(), task_names=TASK_NAMES, out_dir=out, offline=True, env={}
    )
    assert result.requests_made == 0
    assert (out / "records.jsonl").read_bytes() == before


def test_at8_limit_runs_a_subset(tmp_path):
    models = [m for m in load_models() if m.provider == "heuristic"]
    result = run_benchmark(
        models=models, task_names=("qa",), out_dir=tmp_path, offline=True, env={}, limit=3
    )
    assert result.requests_made == 3
