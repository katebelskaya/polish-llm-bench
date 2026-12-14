"""The model registry, the pricing table and the CLI agree with each other."""

from __future__ import annotations

import datetime as dt

from polish_llm_bench.cli import main
from polish_llm_bench.config import load_models, read_dotenv, select_models
from polish_llm_bench.pricing import load_pricing
from polish_llm_bench.providers import PROVIDERS


def test_every_model_has_a_known_provider_and_a_priced_or_null_entry():
    pricing = load_pricing()
    names = [m.name for m in load_models()]
    assert len(names) == len(set(names))
    for spec in load_models():
        assert spec.provider in PROVIDERS, spec.name
        assert spec.tool_mode in ("native", "prompt")
        if spec.pricing is not None:
            assert pricing.rate(spec.pricing, dt.date(2026, 12, 11)) is not None, spec.name


def test_select_models_rejects_unknown_names():
    models = load_models()
    assert [m.name for m in select_models(models, "heuristic-baseline")] == ["heuristic-baseline"]
    try:
        select_models(models, "no-such-model")
    except ValueError as exc:
        assert "no-such-model" in str(exc)
    else:
        raise AssertionError("unknown model accepted")


def test_dotenv_reader(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nA=1\nB=\nC='x y'\n", encoding="utf-8")
    assert read_dotenv(env) == {"A": "1", "C": "x y"}


def test_cli_data_verify_and_models(capsys):
    assert main(["data", "verify"]) == 0
    assert "data OK" in capsys.readouterr().out
    assert main(["models"]) == 0
    assert "heuristic-baseline" in capsys.readouterr().out


def test_cli_offline_run_and_report(tmp_path, capsys):
    out = tmp_path / "run"
    code = main(
        [
            "run",
            "--offline",
            "--models",
            "heuristic-baseline,gpt-6.2-sol",
            "--limit",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert main(["report", str(out)]) == 0
    assert (out / "leaderboard.md").exists()
    assert "gpt-6.2-sol (offline)" in (out / "leaderboard.md").read_text(encoding="utf-8")
