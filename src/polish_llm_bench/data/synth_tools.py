"""Synthetic Polish requests for the tool-calling task, with gold function calls.

Each request comes with the date the assistant is told is "today", so relative dates
("pojutrze", "w najbliższą sobotę") have one right answer. Requests use inflected city names
("w Gdańsku", "dla Wrocławia"), numbers as words ("dla czterech osób") and times in words
("o wpół do ósmej wieczorem"). Six requests should get no tool call at all.
"""

from __future__ import annotations

import datetime as dt
import random

from polish_llm_bench.data import polish as pl

SEED = 2026

DATE = {"type": "string", "description": "Data w formacie RRRR-MM-DD", "x-match": "date"}
TIME = {"type": "string", "description": "Godzina w formacie GG:MM", "x-match": "time"}
CITY = {
    "type": "string",
    "description": "Nazwa miasta w mianowniku, np. Kraków",
    "x-match": "exact",
}

TOOLS: list[dict] = [
    {
        "name": "get_weather",
        "description": "Prognoza pogody dla miasta na wskazany dzień.",
        "parameters": {
            "type": "object",
            "properties": {"city": CITY, "date": DATE},
            "required": ["city", "date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_air_quality",
        "description": "Aktualna jakość powietrza (poziom smogu) w mieście.",
        "parameters": {
            "type": "object",
            "properties": {"city": CITY},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
    {
        "name": "find_events",
        "description": "Wyszukuje wydarzenia kulturalne i sportowe w mieście.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": CITY,
                "category": {
                    "type": "string",
                    "enum": ["koncert", "teatr", "wystawa", "sport", "warsztaty"],
                    "description": "Rodzaj wydarzenia",
                    "x-match": "exact",
                },
                "date": {**DATE, "description": "Dzień wydarzenia (opcjonalnie), RRRR-MM-DD"},
            },
            "required": ["city", "category"],
            "additionalProperties": False,
        },
    },
    {
        "name": "book_table",
        "description": "Rezerwuje stolik w restauracji.",
        "parameters": {
            "type": "object",
            "properties": {
                "restaurant": {
                    "type": "string",
                    "description": "Nazwa restauracji",
                    "x-match": "text",
                },
                "date": DATE,
                "time": TIME,
                "people": {
                    "type": "integer",
                    "description": "Liczba osób",
                    "x-match": "integer",
                },
            },
            "required": ["restaurant", "date", "time", "people"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_reminder",
        "description": "Ustawia przypomnienie o wskazanej porze.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Treść przypomnienia", "x-match": "text"},
                "date": DATE,
                "time": TIME,
            },
            "required": ["text", "date", "time"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_calendar_event",
        "description": "Dodaje wydarzenie do kalendarza.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Tytuł wydarzenia", "x-match": "text"},
                "date": DATE,
                "start_time": TIME,
                "duration_minutes": {
                    "type": "integer",
                    "description": "Czas trwania w minutach",
                    "x-match": "integer",
                },
            },
            "required": ["title", "date", "start_time", "duration_minutes"],
            "additionalProperties": False,
        },
    },
    {
        "name": "convert_units",
        "description": "Przelicza wartość z jednej jednostki na inną.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Wartość", "x-match": "number"},
                "from_unit": {
                    "type": "string",
                    "enum": list(pl.UNITS),
                    "description": "Jednostka źródłowa",
                    "x-match": "exact",
                },
                "to_unit": {
                    "type": "string",
                    "enum": list(pl.UNITS),
                    "description": "Jednostka docelowa",
                    "x-match": "exact",
                },
            },
            "required": ["value", "from_unit", "to_unit"],
            "additionalProperties": False,
        },
    },
    {
        "name": "translate_text",
        "description": "Tłumaczy tekst na wskazany język.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Tekst do przetłumaczenia",
                    "x-match": "text",
                },
                "target_language": {
                    "type": "string",
                    "enum": list(pl.LANGUAGES),
                    "description": "Kod języka docelowego (ISO 639-1)",
                    "x-match": "exact",
                },
            },
            "required": ["text", "target_language"],
            "additionalProperties": False,
        },
    },
]

RESTAURANTS = (
    "Pod Lipą",
    "Zielona Weranda",
    "Stara Piekarnia",
    "Bistro Kąt",
    "Pierogarnia Na Rogu",
    "Smaki Mazur",
)
REMINDERS = (
    "podlać kwiaty",
    "zadzwonić do babci",
    "zabrać parasol",
    "oddać książki do biblioteki",
    "kupić bilety do kina",
    "nakarmić kota",
    "wysłać raport",
    "przygotować prezentację",
    "odebrać paczkę",
    "wynieść śmieci",
)
# Requests put the title in the accusative ("dodaj lekcję"); the gold keeps the nominative.
TITLES = (
    ("spotkanie z zespołem", "spotkanie z zespołem"),
    ("przegląd projektu", "przegląd projektu"),
    ("lekcja angielskiego", "lekcję angielskiego"),
    ("trening na siłowni", "trening na siłowni"),
    ("rozmowa z klientem", "rozmowę z klientem"),
    ("planowanie sprintu", "planowanie sprintu"),
)
# A duration comes after "na" ("na godzinę") or stands alone ("potrwa godzinę").
DURATIONS = (
    ("na godzinę", "godzinę", 60),
    ("na pół godziny", "pół godziny", 30),
    ("na półtorej godziny", "półtorej godziny", 90),
    ("na dwie godziny", "dwie godziny", 120),
    ("na 45 minut", "45 minut", 45),
)
PHRASES = (
    "Dziękuję za zaproszenie.",
    "Gdzie jest najbliższy przystanek autobusowy?",
    "Miłego weekendu!",
    "Czy mogę prosić o rachunek?",
    "Bardzo smaczny obiad.",
    "Proszę mówić wolniej.",
)
# Each category has its own phrasings, so a request never just repeats the enum value.
CATEGORIES = {
    "koncert": ("koncerty", "koncerty", "jakiś koncert"),
    "teatr": ("spektakle teatralne", "spektakle teatralne", "coś w teatrze"),
    "wystawa": ("wystawy", "wystawy", "jakaś wystawa"),
    "sport": ("wydarzenia sportowe", "wydarzenia sportowe", "jakiś mecz"),
    "warsztaty": ("warsztaty", "warsztaty", "jakieś warsztaty"),
}
# Spoken-style times test reading the time, not copying digits.
TIMES = (
    ("o 19:30", "19:30"),
    ("o 18:00", "18:00"),
    ("o 20.15", "20:15"),
    ("o 8 rano", "08:00"),
    ("o siódmej wieczorem", "19:00"),
    ("o wpół do ósmej wieczorem", "19:30"),
    ("w południe", "12:00"),
    ("o 14:15", "14:15"),
    ("o trzeciej po południu", "15:00"),
    ("o dziewiątej rano", "09:00"),
)
NO_CALL = (
    "Dziękuję, to wszystko na dziś!",
    "Opowiedz mi jakiś dowcip o programistach.",
    "Zarezerwuj stolik.",
    "Jaka będzie pogoda?",
    "Kto napisał „Pana Tadeusza”?",
    "Przypomnij mi o czymś ważnym.",
)
PLAN = (
    ("get_weather", 8),
    ("get_air_quality", 5),
    ("find_events", 8),
    ("book_table", 7),
    ("set_reminder", 7),
    ("create_calendar_event", 7),
    ("convert_units", 6),
    ("translate_text", 6),
    (None, len(NO_CALL)),
)


def _when(rng: random.Random, today: dt.date) -> tuple[str, str | None, dt.date]:
    """A future day as (bare phrase, phrase after 'na' or None, date)."""
    kind = rng.randrange(6)
    if kind == 0:
        return "jutro", "na jutro", today + dt.timedelta(days=1)
    if kind == 1:
        return "pojutrze", "na pojutrze", today + dt.timedelta(days=2)
    if kind == 2:
        return "za tydzień", None, today + dt.timedelta(days=7)
    if kind == 3:
        weekday = rng.choice([w for w in range(7) if w != today.weekday()])
        ahead = (weekday - today.weekday()) % 7
        bare = pl.nearest_weekday_phrase(weekday)
        after_na = f"na {pl.nearest_weekday_phrase(weekday, with_w=False)}"
        return bare, after_na, today + dt.timedelta(days=ahead)
    day = today + dt.timedelta(days=rng.randrange(3, 60))
    year = None if day.year == today.year else "r."
    text = pl.date_words(day, year) if kind == 4 else pl.date_ordinal_words(day, year)
    return text, f"na {text}", day


def _when_na(rng: random.Random, today: dt.date) -> tuple[str, str, dt.date]:
    while True:
        bare, after_na, day = _when(rng, today)
        if after_na is not None:
            return bare, after_na, day


def _weather(rng, today):
    city = rng.choice(pl.CITIES)
    style = rng.randrange(3)
    if style == 1:
        _, after_na, day = _when_na(rng, today)
        text = f"Sprawdź prognozę pogody dla {city.gen} {after_na}."
    else:
        bare, _, day = _when(rng, today)
        if style == 0:
            text = f"Jaka będzie pogoda {bare} {city.in_}?"
        else:
            text = f"Czy {bare} będzie padać {city.in_}?"
    return text, {"name": "get_weather", "arguments": {"city": city.nom, "date": day.isoformat()}}


def _air(rng, today):
    city = rng.choice(pl.CITIES)
    text = rng.choice(
        (
            f"Jak tam smog {city.in_}?",
            f"Jaka jest teraz jakość powietrza {city.in_}?",
            f"Sprawdź jakość powietrza dla {city.gen}.",
        )
    )
    return text, {"name": "get_air_quality", "arguments": {"city": city.nom}}


def _events(rng, today):
    city = rng.choice(pl.CITIES)
    category = rng.choice(sorted(CATEGORIES))
    plural, plural_acc, wish = CATEGORIES[category]
    args = {"city": city.nom, "category": category}
    style = rng.randrange(3)
    if style == 1:
        text = f"Znajdź mi {plural_acc} {city.in_}."
    else:
        bare, _, day = _when(rng, today)
        args["date"] = day.isoformat()
        if style == 0:
            text = f"Jakie {plural} są {city.in_} {bare}?"
        else:
            text = f"Co ciekawego dzieje się {city.in_} {bare}? Najchętniej {wish}."
    return text, {"name": "find_events", "arguments": args}


def _table(rng, today):
    restaurant = rng.choice(RESTAURANTS)
    people = rng.choice((2, 3, 4, 5, 6, 8))
    time_txt, hhmm = rng.choice(TIMES)
    style = rng.randrange(3)
    if style == 0:
        bare, _, day = _when(rng, today)
        text = (
            f"Zarezerwuj stolik w restauracji {restaurant} {bare} {time_txt} "
            f"dla {pl.PEOPLE_GEN[people]} osób."
        )
    elif style == 1:
        bare, _, day = _when(rng, today)
        text = (
            f"Poproszę rezerwację w restauracji {restaurant} na {pl.PEOPLE_ACC[people]}, "
            f"{bare}, {time_txt}."
        )
    else:
        _, after_na, day = _when_na(rng, today)
        text = (
            f"Chcę zarezerwować stolik dla {people} osób w restauracji {restaurant} "
            f"{after_na} {time_txt}."
        )
    args = {"restaurant": restaurant, "date": day.isoformat(), "time": hhmm, "people": people}
    return text, {"name": "book_table", "arguments": args}


def _reminder(rng, today):
    task = rng.choice(REMINDERS)
    time_txt, hhmm = rng.choice(TIMES)
    style = rng.randrange(3)
    if style == 1:
        _, after_na, day = _when_na(rng, today)
        text = f"Ustaw przypomnienie {after_na} {time_txt}: {task}."
    else:
        bare, _, day = _when(rng, today)
        if style == 0:
            text = f"Przypomnij mi {bare} {time_txt}, żeby {task}."
        else:
            text = f"Dodaj przypomnienie: {task}, {bare} {time_txt}."
    args = {"text": task, "date": day.isoformat(), "time": hhmm}
    return text, {"name": "set_reminder", "arguments": args}


def _calendar(rng, today):
    title, title_acc = rng.choice(TITLES)
    dur_na, dur_bare, minutes = rng.choice(DURATIONS)
    time_txt, hhmm = rng.choice(TIMES)
    style = rng.randrange(3)
    if style == 1:
        _, after_na, day = _when_na(rng, today)
        text = f"Zaplanuj {title_acc} {after_na} {time_txt}; potrwa {dur_bare}."
    else:
        bare, _, day = _when(rng, today)
        if style == 0:
            text = f"Dodaj do kalendarza {title_acc} {bare} {time_txt}, {dur_na}."
        else:
            text = (
                f"Wpisz mi do kalendarza: {title}, {bare}, start {hhmm}, "
                f"czas trwania {minutes} minut."
            )
    args = {
        "title": title,
        "date": day.isoformat(),
        "start_time": hhmm,
        "duration_minutes": minutes,
    }
    return text, {"name": "create_calendar_event", "arguments": args}


def _convert(rng, today):
    src, dst = rng.choice(pl.UNIT_PAIRS)
    if src in ("C", "F"):
        value = float(rng.choice((20, 25, 30, 70, 86, 100)))
    else:
        value = rng.choice((2.0, 3.0, 3.5, 5.0, 12.0, 15.0, 22.0, 42.0, 100.0))
    unit_from, unit_to = pl.UNITS[src], pl.UNITS[dst]
    amount = f"{pl.number_pl(value)} {pl.plural_form(value, unit_from.forms)}"
    style = rng.randrange(3)
    if style == 0:
        text = f"Ile to {amount} w {unit_to.loc_pl}?"
    elif style == 1 or src not in ("km", "kg"):
        text = f"Przelicz {amount} na {unit_to.acc_pl}."
    else:
        text = f"Zamień {pl.number_pl(value)} {src} na {unit_to.acc_pl}."
    args = {"value": value, "from_unit": src, "to_unit": dst}
    return text, {"name": "convert_units", "arguments": args}


def _translate(rng, today):
    phrase = rng.choice(PHRASES)
    code = rng.choice(sorted(pl.LANGUAGES))
    lang_acc, lang_adv = pl.LANGUAGES[code]
    text = rng.choice(
        (
            f"Przetłumacz na {lang_acc}: {phrase}",
            f"Jak powiedzieć po {lang_adv}: „{phrase}”?",
            f"Potrzebuję tego zdania po {lang_adv}: {phrase}",
        )
    )
    return text, {"name": "translate_text", "arguments": {"text": phrase, "target_language": code}}


BUILDERS = {
    "get_weather": _weather,
    "get_air_quality": _air,
    "find_events": _events,
    "book_table": _table,
    "set_reminder": _reminder,
    "create_calendar_event": _calendar,
    "convert_units": _convert,
    "translate_text": _translate,
}


def generate(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for tool, count in PLAN:
        for i in range(count):
            today = dt.date(2026, 1, 5) + dt.timedelta(days=rng.randrange(320))
            if tool is None:
                rows.append((today, NO_CALL[i], None))
            else:
                text, gold = BUILDERS[tool](rng, today)
                rows.append((today, text, gold))
    rng.shuffle(rows)
    return [
        {"id": f"tool-{n:03d}", "today": today.isoformat(), "request": text, "gold": gold}
        for n, (today, text, gold) in enumerate(rows, start=1)
    ]
