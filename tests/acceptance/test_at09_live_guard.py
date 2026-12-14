"""AT-9: live mode without credentials stops before any request and names what is missing."""

from __future__ import annotations

import pytest

from polish_llm_bench import providers
from polish_llm_bench.config import load_models, missing_env
from polish_llm_bench.runner import MissingCredentials, run_benchmark


def test_at9_live_run_without_credentials_stops_early(tmp_path, monkeypatch):
    def no_clients(*args, **kwargs):
        raise AssertionError("a live client was built")

    monkeypatch.setattr(providers, "make_live_client", no_clients)
    with pytest.raises(MissingCredentials) as info:
        run_benchmark(
            models=load_models(), task_names=("qa",), out_dir=tmp_path, offline=False, env={}
        )
    message = str(info.value)
    for variable in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "AWS_REGION",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "BIELIK_BASE_URL",
        "PLLUM_BASE_URL",
    ):
        assert variable in message
    assert not (tmp_path / "records.jsonl").exists()


def test_at9_requirements_are_met_by_a_complete_environment(tmp_path):
    home = tmp_path / "home"
    (home / ".config" / "gcloud").mkdir(parents=True)
    (home / ".config" / "gcloud" / "application_default_credentials.json").write_text("{}")
    env = {
        "HOME": str(home),
        "ANTHROPIC_API_KEY": "k",
        "OPENAI_API_KEY": "k",
        "GOOGLE_CLOUD_PROJECT": "p",
        "AWS_REGION": "us-east-1",
        "AWS_PROFILE": "default",
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_API_KEY": "k",
        "AZURE_OPENAI_DEPLOYMENT": "d",
        "BIELIK_BASE_URL": "http://localhost:8000/v1",
        "PLLUM_BASE_URL": "http://localhost:8001/v1",
    }
    for spec in load_models():
        assert missing_env(spec, env) == [], spec.name


def test_at9_heuristic_needs_nothing():
    for spec in load_models():
        if spec.provider == "heuristic":
            assert missing_env(spec, {}) == []
