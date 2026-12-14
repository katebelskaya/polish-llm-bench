"""The baseline's readers for Polish dates, times, numbers and places."""

from __future__ import annotations

import datetime as dt

import pytest

from polish_llm_bench.providers import heuristic as h

MONDAY = dt.date(2026, 3, 2)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Jaka będzie pogoda jutro w Gdańsku?", dt.date(2026, 3, 3)),
        ("Przypomnij mi pojutrze", dt.date(2026, 3, 4)),
        ("w najbliższą sobotę", dt.date(2026, 3, 7)),
        ("za tydzień", dt.date(2026, 3, 9)),
        ("na 15 maja", dt.date(2026, 5, 15)),
        ("piętnastego stycznia", dt.date(2027, 1, 15)),
    ],
)
def test_relative_dates(text, expected):
    assert h.relative_date(text, MONDAY) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("o 19:30", "19:30"),
        ("o 20.15", "20:15"),
        ("o 8 rano", "08:00"),
        ("o siódmej wieczorem", "19:00"),
        ("o wpół do ósmej wieczorem", "19:30"),
        ("w południe", "12:00"),
        ("o trzeciej po południu", "15:00"),
        ("Początek o osiemnastej.", "18:00"),
    ],
)
def test_times(text, expected):
    assert h.find_time(text) == expected


def test_amounts_and_number_words():
    assert h.parse_amount("Czynsz: 2 800,00 zł") == 2800.0
    assert h.parse_amount("2,6 tys. zł") == 2600.0
    assert h.parse_amount("kosztuje 35 zł 50 gr") == 35.5
    assert h.words_number("dla czterech osób") == 4
    assert h.words_number("maksymalnie dwadzieścia pięć osób") == 25


def test_places_in_any_case():
    assert h.find_places("Proszę o odbiór z Torunia, nie z Gdyni.", h.CITY_FORMS) == [
        "Toruń",
        "Gdynia",
    ]
    assert h.find_places("mieszkanie na Jeżycach", h.DISTRICT_FORMS) == ["Jeżyce"]


def test_dates_in_documents():
    found = [d for _, d in h.find_dates("od 1 kwietnia 2026 r., zgłoszenia do 15.04.2026")]
    assert found == [dt.date(2026, 4, 1), dt.date(2026, 4, 15)]
