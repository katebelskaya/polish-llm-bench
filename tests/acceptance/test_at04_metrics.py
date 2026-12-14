"""AT-4: metrics match hand-computed values on Polish text."""

from __future__ import annotations

import datetime as dt

import pytest
import sacrebleu

from polish_llm_bench.metrics.fields import Counts, compare_fields, micro_f1
from polish_llm_bench.metrics.stats import bootstrap_ci, percentile
from polish_llm_bench.metrics.text import chrf, exact_match, normalize, rouge_l, token_f1
from polish_llm_bench.metrics.toolcalls import call_correct
from polish_llm_bench.pricing import load_pricing


def test_normalize_keeps_polish_letters():
    assert normalize("  Łódź,  KRAKÓW! ") == "łódź kraków"
    assert normalize("Łódź") != normalize("Lodz")


def test_exact_match_and_f1():
    assert exact_match("Kraków", ["kraków."]) == 1.0
    assert exact_match("w Krakowie", ["Kraków"]) == 0.0
    assert token_f1("stolica Polski", ["stolicą Polski"]) == pytest.approx(0.5)
    # the maximum over gold answers: the generative answer matches the inflected form
    golds = ["kompilację poglądów różnych rabinów", "kompilacją poglądów różnych rabinów"]
    assert token_f1("kompilacją poglądów", golds) == pytest.approx(2 / 3)
    assert token_f1("", golds) == 0.0


def test_rouge_l_hand_computed():
    # LCS("ala ma kota", "ala ma psa i kota") = 3; P = 3/3, R = 3/5
    assert rouge_l("ala ma kota", "ala ma psa i kota") == pytest.approx(0.75)
    assert rouge_l("żółta łódź płynie", "żółta łódź stoi") == pytest.approx(2 / 3)
    assert rouge_l("", "cokolwiek") == 0.0


def test_rouge_l_keeps_polish_words_apart():
    # "łoś" (elk) and "oś" (axis) are different words.
    assert rouge_l("łoś", "oś") == 0.0


def test_default_rouge_package_tokenizer_breaks_polish():
    rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")
    scorer = rouge_scorer.RougeScorer(["rougeL"])
    # Its default tokenizer drops non-ASCII letters, so both words become "o".
    assert scorer.score("oś", "łoś")["rougeL"].fmeasure == 1.0
    # On ASCII text the two implementations agree.
    ref, hyp = "the cat sat on the mat today", "the cat lay on a mat"
    assert rouge_l(hyp, ref) == pytest.approx(scorer.score(ref, hyp)["rougeL"].fmeasure)


def test_chrf_matches_sacrebleu():
    hyp = "Rozporządzenie ustanawia zasady ochrony stad ryb."
    ref = "Rozporządzenie określa zasady ochrony stad ryb w państwach trzecich."
    expected = sacrebleu.metrics.CHRF().sentence_score(hyp, [ref]).score
    assert chrf(hyp, ref) == pytest.approx(expected)
    assert chrf(ref, ref) == pytest.approx(100.0)
    assert chrf("", ref) == 0.0


def test_field_f1():
    types = {
        "city": {"type": "city"},
        "date": {"type": "date"},
        "price_pln": {"type": "number"},
        "max_participants": {"type": "integer"},
    }
    gold = {"city": "Kraków", "date": "2026-03-15", "price_pln": 40.0, "max_participants": None}
    pred = {"city": "kraków", "date": "15.03.2026", "price_pln": "40,00", "max_participants": 30}
    counts = compare_fields(pred, gold, types)
    assert counts == Counts(tp=3, fp=1, fn=0)
    assert micro_f1([counts]) == pytest.approx(6 / 7)
    # a wrong value is both a false positive and a false negative
    assert compare_fields({"city": "Krakowie"}, {"city": "Kraków"}, types) == Counts(0, 1, 1)
    # a missing value is a false negative
    assert compare_fields({}, {"city": "Kraków"}, types) == Counts(0, 0, 1)


TOOLS = {
    "set_reminder": {
        "name": "set_reminder",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "x-match": "text"},
                "date": {"type": "string", "x-match": "date"},
                "time": {"type": "string", "x-match": "time"},
            },
            "required": ["text", "date", "time"],
        },
    }
}
GOLD = {
    "name": "set_reminder",
    "arguments": {"text": "podlać kwiaty", "date": "2026-03-04", "time": "08:00"},
}


def test_tool_call_accuracy_rules():
    inflected = {"text": "Podlej kwiaty", "date": "2026-03-04", "time": "8:00"}
    assert call_correct([{"name": "set_reminder", "arguments": inflected}], GOLD, TOOLS)
    wrong_date = {**GOLD["arguments"], "date": "2026-03-05"}
    assert not call_correct([{"name": "set_reminder", "arguments": wrong_date}], GOLD, TOOLS)
    extra = {**GOLD["arguments"], "priority": "high"}
    assert not call_correct([{"name": "set_reminder", "arguments": extra}], GOLD, TOOLS)
    assert not call_correct([], GOLD, TOOLS)
    two_calls = [GOLD, GOLD]
    assert not call_correct(two_calls, GOLD, TOOLS)
    assert call_correct([], None, TOOLS)
    assert not call_correct([GOLD], None, TOOLS)


def test_percentiles_use_linear_interpolation():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([7.0], 95) == 7.0


def test_bootstrap_interval_contains_the_mean():
    values = [0.0, 1.0] * 25
    low, high = bootstrap_ci(values, lambda xs: sum(xs) / len(xs), n=1000, seed=0)
    assert low < 0.5 < high
    assert bootstrap_ci(values, lambda xs: sum(xs) / len(xs), n=1000, seed=0) == (low, high)


def test_cost_math_and_price_periods(root):
    pricing = load_pricing(root / "configs" / "pricing.yaml")
    # $4 / $20 per 1M tokens
    cost = pricing.cost("claude-opus-5-5", 1000, 500, on=dt.date(2026, 12, 11))
    assert cost == pytest.approx(1000 * 4 / 1e6 + 500 * 20 / 1e6)
    # introductory price until the end of 2026, list price after it
    early = pricing.cost("gemini-3.8-flash", 1_000_000, 0, on=dt.date(2026, 12, 31))
    late = pricing.cost("gemini-3.8-flash", 1_000_000, 0, on=dt.date(2027, 1, 1))
    assert (early, late) == (pytest.approx(0.75), pytest.approx(1.50))
    assert pricing.cost(None, 1000, 1000, on=dt.date(2026, 12, 11)) is None
    assert pricing.cost("claude-opus-5-5", None, 10, on=dt.date(2026, 12, 11)) is None
