"""The Polish tables the generators and the baseline share."""

from __future__ import annotations

import datetime as dt

import pytest

from polish_llm_bench.data import polish as pl


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (1, "pierwszego"),
        (8, "ósmego"),
        (15, "piętnastego"),
        (20, "dwudziestego"),
        (21, "dwudziestego pierwszego"),
        (30, "trzydziestego"),
        (31, "trzydziestego pierwszego"),
    ],
)
def test_day_ordinals(day, expected):
    assert pl.day_ordinal_gen(day) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, "mila"), (2, "mile"), (4, "mile"), (5, "mil"), (12, "mil"), (22, "mile"), (3.5, "mili")],
)
def test_numeral_noun_agreement(value, expected):
    assert pl.plural_form(value, pl.UNITS["mi"].forms) == expected


def test_cardinals_and_money():
    assert pl.cardinal_nom(25) == "dwadzieścia pięć"
    assert pl.cardinal_nom(150) == "sto pięćdziesiąt"
    assert pl.money_pl(2800) == "2 800"
    assert pl.money_pl(35.5) == "35,50"
    assert pl.money_pl(40, decimals=True) == "40,00"
    assert pl.number_pl(3.5) == "3,5"


def test_weekday_phrases_and_dates():
    assert pl.weekday_after_w(1) == "we wtorek"
    assert pl.weekday_after_w(2) == "w środę"
    assert pl.nearest_weekday_phrase(5) == "w najbliższą sobotę"
    assert pl.nearest_weekday_phrase(4, with_w=False) == "najbliższy piątek"
    day = dt.date(2026, 3, 2)
    assert pl.date_words(day) == "2 marca 2026 r."
    assert pl.date_numeric(day) == "02.03.2026"
    assert pl.today_sentence(day) == "Dzisiaj jest poniedziałek, 2 marca 2026 r. (2026-03-02)."


def test_every_city_has_three_distinct_case_slots():
    for city in pl.CITIES:
        assert city.nom and city.gen and city.loc
        assert city.in_.startswith(("w ", "we "))
    assert pl.CITY_BY_NOM["Wrocław"].in_ == "we Wrocławiu"
    assert pl.place_forms(pl.CITIES)["białymstoku"] == "Białystok"
