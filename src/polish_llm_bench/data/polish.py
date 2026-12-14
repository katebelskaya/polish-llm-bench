"""Polish language resources: case forms of place names, dates, numerals and units.

The synthetic data generators use these to write natural Polish, and the heuristic baseline
uses the same tables to read it back. Every form here is standard written Polish.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    """A place name in the cases the generators need.

    nom: mianownik ("Kraków"), gen: dopełniacz ("dla Krakowa"), loc: miejscownik ("w Krakowie"),
    prep: the preposition before the locative ("w", "we" or "na").
    """

    nom: str
    gen: str
    loc: str
    prep: str = "w"

    @property
    def in_(self) -> str:
        """'w Krakowie', 'we Wrocławiu', 'na Mokotowie'."""
        return f"{self.prep} {self.loc}"


CITIES: tuple[Place, ...] = (
    Place("Warszawa", "Warszawy", "Warszawie"),
    Place("Kraków", "Krakowa", "Krakowie"),
    Place("Łódź", "Łodzi", "Łodzi"),
    Place("Wrocław", "Wrocławia", "Wrocławiu", "we"),
    Place("Poznań", "Poznania", "Poznaniu"),
    Place("Gdańsk", "Gdańska", "Gdańsku"),
    Place("Szczecin", "Szczecina", "Szczecinie"),
    Place("Bydgoszcz", "Bydgoszczy", "Bydgoszczy"),
    Place("Lublin", "Lublina", "Lublinie"),
    Place("Białystok", "Białegostoku", "Białymstoku"),
    Place("Katowice", "Katowic", "Katowicach"),
    Place("Gdynia", "Gdyni", "Gdyni"),
    Place("Toruń", "Torunia", "Toruniu"),
    Place("Rzeszów", "Rzeszowa", "Rzeszowie"),
    Place("Kielce", "Kielc", "Kielcach"),
    Place("Olsztyn", "Olsztyna", "Olsztynie"),
    Place("Opole", "Opola", "Opolu"),
    Place("Zielona Góra", "Zielonej Góry", "Zielonej Górze"),
    Place("Częstochowa", "Częstochowy", "Częstochowie"),
    Place("Sopot", "Sopotu", "Sopocie"),
    Place("Zakopane", "Zakopanego", "Zakopanem"),
    Place("Gliwice", "Gliwic", "Gliwicach"),
)

CITY_BY_NOM: dict[str, Place] = {c.nom: c for c in CITIES}

DISTRICTS: dict[str, tuple[Place, ...]] = {
    "Warszawa": (
        Place("Mokotów", "Mokotowa", "Mokotowie", "na"),
        Place("Wola", "Woli", "Woli", "na"),
        Place("Żoliborz", "Żoliborza", "Żoliborzu", "na"),
        Place("Ursynów", "Ursynowa", "Ursynowie", "na"),
    ),
    "Kraków": (
        Place("Krowodrza", "Krowodrzy", "Krowodrzy", "na"),
        Place("Podgórze", "Podgórza", "Podgórzu", "w"),
        Place("Nowa Huta", "Nowej Huty", "Nowej Hucie", "w"),
        Place("Dębniki", "Dębnik", "Dębnikach", "na"),
    ),
    "Poznań": (
        Place("Jeżyce", "Jeżyc", "Jeżycach", "na"),
        Place("Wilda", "Wildy", "Wildzie", "na"),
        Place("Grunwald", "Grunwaldu", "Grunwaldzie", "na"),
        Place("Łazarz", "Łazarza", "Łazarzu", "na"),
    ),
    "Wrocław": (
        Place("Krzyki", "Krzyków", "Krzykach", "na"),
        Place("Psie Pole", "Psiego Pola", "Psim Polu", "na"),
        Place("Śródmieście", "Śródmieścia", "Śródmieściu", "w"),
    ),
    "Gdańsk": (
        Place("Wrzeszcz", "Wrzeszcza", "Wrzeszczu", "we"),
        Place("Oliwa", "Oliwy", "Oliwie", "w"),
        Place("Przymorze", "Przymorza", "Przymorzu", "na"),
        Place("Zaspa", "Zaspy", "Zaspie", "na"),
    ),
    "Łódź": (
        Place("Bałuty", "Bałut", "Bałutach", "na"),
        Place("Widzew", "Widzewa", "Widzewie", "na"),
        Place("Polesie", "Polesia", "Polesiu", "na"),
    ),
    "Lublin": (
        Place("Czuby", "Czubów", "Czubach", "na"),
        Place("Wieniawa", "Wieniawy", "Wieniawie", "na"),
    ),
    "Szczecin": (
        Place("Pogodno", "Pogodna", "Pogodnie", "na"),
        Place("Pomorzany", "Pomorzan", "Pomorzanach", "na"),
    ),
}


def place_forms(places: tuple[Place, ...] | list[Place]) -> dict[str, str]:
    """Every case form (lowercased) mapped to its nominative."""
    forms: dict[str, str] = {}
    for p in places:
        for form in (p.nom, p.gen, p.loc):
            forms.setdefault(form.lower(), p.nom)
    return forms


ALL_DISTRICTS: tuple[Place, ...] = tuple(d for ds in DISTRICTS.values() for d in ds)


MONTHS_GEN = (
    "stycznia",
    "lutego",
    "marca",
    "kwietnia",
    "maja",
    "czerwca",
    "lipca",
    "sierpnia",
    "września",
    "października",
    "listopada",
    "grudnia",
)

_ORD_UNITS_GEN = (
    "",
    "pierwszego",
    "drugiego",
    "trzeciego",
    "czwartego",
    "piątego",
    "szóstego",
    "siódmego",
    "ósmego",
    "dziewiątego",
)
_ORD_TEENS_GEN = (
    "dziesiątego",
    "jedenastego",
    "dwunastego",
    "trzynastego",
    "czternastego",
    "piętnastego",
    "szesnastego",
    "siedemnastego",
    "osiemnastego",
    "dziewiętnastego",
)


def day_ordinal_gen(day: int) -> str:
    """Day of month as a genitive ordinal: 15 -> 'piętnastego', 21 -> 'dwudziestego pierwszego'."""
    if not 1 <= day <= 31:
        raise ValueError(day)
    if day < 10:
        return _ORD_UNITS_GEN[day]
    if day < 20:
        return _ORD_TEENS_GEN[day - 10]
    tens = "dwudziestego" if day < 30 else "trzydziestego"
    unit = day % 10
    return tens if unit == 0 else f"{tens} {_ORD_UNITS_GEN[unit]}"


DAY_ORDINALS_GEN: dict[str, int] = {day_ordinal_gen(d): d for d in range(1, 32)}

WEEKDAYS_NOM = ("poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela")
WEEKDAYS_ACC = ("poniedziałek", "wtorek", "środę", "czwartek", "piątek", "sobotę", "niedzielę")
_WEEKDAY_FEMININE = (False, False, True, False, False, True, True)


def weekday_after_w(weekday: int) -> str:
    """'w poniedziałek', 'we wtorek', 'w środę' ... (Monday = 0)."""
    prep = "we" if weekday == 1 else "w"
    return f"{prep} {WEEKDAYS_ACC[weekday]}"


def nearest_weekday_phrase(weekday: int, with_w: bool = True) -> str:
    """'w najbliższy piątek' / 'w najbliższą sobotę' (or without 'w', after 'na')."""
    adj = "najbliższą" if _WEEKDAY_FEMININE[weekday] else "najbliższy"
    phrase = f"{adj} {WEEKDAYS_ACC[weekday]}"
    return f"w {phrase}" if with_w else phrase


def date_numeric(d: dt.date) -> str:
    """15.03.2026"""
    return f"{d.day:02d}.{d.month:02d}.{d.year}"


def date_words(d: dt.date, year: str | None = "r.") -> str:
    """'15 marca 2026 r.' (year='r.'), '15 marca 2026 roku' ('roku'), '15 marca' (None)."""
    base = f"{d.day} {MONTHS_GEN[d.month - 1]}"
    if year is None:
        return base
    return f"{base} {d.year} {year}"


def date_ordinal_words(d: dt.date, year: str | None = "r.") -> str:
    """'piętnastego marca 2026 r.'"""
    base = f"{day_ordinal_gen(d.day)} {MONTHS_GEN[d.month - 1]}"
    if year is None:
        return base
    return f"{base} {d.year} {year}"


def today_sentence(d: dt.date) -> str:
    """'Dzisiaj jest poniedziałek, 2 marca 2026 r. (2026-03-02).'"""
    return f"Dzisiaj jest {WEEKDAYS_NOM[d.weekday()]}, {date_words(d)} ({d.isoformat()})."


HOURS_FEM = (
    "",
    "pierwszej",
    "drugiej",
    "trzeciej",
    "czwartej",
    "piątej",
    "szóstej",
    "siódmej",
    "ósmej",
    "dziewiątej",
    "dziesiątej",
    "jedenastej",
    "dwunastej",
)


_UNITS_NOM = ("", "jeden", "dwa", "trzy", "cztery", "pięć", "sześć", "siedem", "osiem", "dziewięć")
_TEENS_NOM = (
    "dziesięć",
    "jedenaście",
    "dwanaście",
    "trzynaście",
    "czternaście",
    "piętnaście",
    "szesnaście",
    "siedemnaście",
    "osiemnaście",
    "dziewiętnaście",
)
_TENS_NOM = (
    "",
    "",
    "dwadzieścia",
    "trzydzieści",
    "czterdzieści",
    "pięćdziesiąt",
    "sześćdziesiąt",
    "siedemdziesiąt",
    "osiemdziesiąt",
    "dziewięćdziesiąt",
)
_HUNDREDS_NOM = ("", "sto", "dwieście", "trzysta")


def cardinal_nom(n: int) -> str:
    """Cardinal numeral, masculine-inanimate nominative, 1..399: 25 -> 'dwadzieścia pięć'."""
    if not 1 <= n <= 399:
        raise ValueError(n)
    parts = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append(_HUNDREDS_NOM[hundreds])
    if 10 <= rest < 20:
        parts.append(_TEENS_NOM[rest - 10])
    else:
        tens, unit = divmod(rest, 10)
        if tens:
            parts.append(_TENS_NOM[tens])
        if unit:
            parts.append(_UNITS_NOM[unit])
    return " ".join(parts)


# Requests count people in two frames: 'dla czterech osób' takes the genitive, 'na cztery
# osoby' the accusative of a feminine noun.
PEOPLE_GEN = {
    2: "dwóch",
    3: "trzech",
    4: "czterech",
    5: "pięciu",
    6: "sześciu",
    7: "siedmiu",
    8: "ośmiu",
    10: "dziesięciu",
    12: "dwunastu",
}
PEOPLE_ACC = {
    2: "dwie osoby",
    3: "trzy osoby",
    4: "cztery osoby",
    5: "pięć osób",
    6: "sześć osób",
    7: "siedem osób",
    8: "osiem osób",
    10: "dziesięć osób",
    12: "dwanaście osób",
}

# The baseline meets numbers written as words in several cases, so every form it can see
# maps back to a value.
NUMBER_WORDS: dict[str, int] = {}
for _n in range(1, 100):
    if _n < 10:
        NUMBER_WORDS[_UNITS_NOM[_n]] = _n
    elif _n < 20:
        NUMBER_WORDS[_TEENS_NOM[_n - 10]] = _n
    elif _n % 10 == 0:
        NUMBER_WORDS[_TENS_NOM[_n // 10]] = _n
NUMBER_WORDS.update({"sto": 100, "dwieście": 200, "trzysta": 300, "jedna": 1, "jedno": 1})
NUMBER_WORDS.update({"dwie": 2, "jednego": 1, "jednej": 1})
NUMBER_WORDS.update({v: k for k, v in PEOPLE_GEN.items()})
NUMBER_WORDS.update(
    {
        "dziewięciu": 9,
        "jedenastu": 11,
        "trzynastu": 13,
        "czternastu": 14,
        "piętnastu": 15,
        "dwudziestu": 20,
        "trzydziestu": 30,
        "czterdziestu": 40,
    }
)

ROOM_ADJECTIVES = {
    "jednopokojowe": 1,
    "dwupokojowe": 2,
    "trzypokojowe": 3,
    "czteropokojowe": 4,
    "kawalerka": 1,
}


def plural_form(value: float, forms: tuple[str, str, str, str]) -> str:
    """Pick the noun form a numeral governs: (one, few, many, fraction).

    1 -> one, 2-4 / 22-24 ... -> few, 5-21 / 25-31 ... -> many, non-integers -> fraction.
    """
    one, few, many, frac = forms
    if value != int(value):
        return frac
    n = int(value)
    if n == 1:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def number_pl(value: float) -> str:
    """3.5 -> '3,5', 12.0 -> '12'."""
    if value == int(value):
        return str(int(value))
    return f"{value:g}".replace(".", ",")


def money_pl(value: float, grouping: bool = True, decimals: bool = False) -> str:
    """2800 -> '2 800', 35.5 -> '35,50' (Polish grouping with spaces, decimal comma)."""
    if decimals or value != int(value):
        whole, frac = f"{value:.2f}".split(".")
        whole_s = f"{int(whole):,}".replace(",", " ") if grouping else whole
        return f"{whole_s},{frac}"
    n = int(value)
    return f"{n:,}".replace(",", " ") if grouping else str(n)


@dataclass(frozen=True)
class Unit:
    """A unit and the forms a request needs: `forms` is (one, few, many, fraction) for the
    numeral before it, `loc_pl` follows 'w' ('w kilometrach'), `acc_pl` follows 'na'
    ('na kilometry')."""

    code: str
    forms: tuple[str, str, str, str]
    loc_pl: str
    acc_pl: str


UNITS: dict[str, Unit] = {
    "km": Unit(
        "km", ("kilometr", "kilometry", "kilometrów", "kilometra"), "kilometrach", "kilometry"
    ),
    "mi": Unit("mi", ("mila", "mile", "mil", "mili"), "milach", "mile"),
    "kg": Unit(
        "kg", ("kilogram", "kilogramy", "kilogramów", "kilograma"), "kilogramach", "kilogramy"
    ),
    "lb": Unit("lb", ("funt", "funty", "funtów", "funta"), "funtach", "funty"),
    "l": Unit("l", ("litr", "litry", "litrów", "litra"), "litrach", "litry"),
    "gal": Unit("gal", ("galon", "galony", "galonów", "galona"), "galonach", "galony"),
    "C": Unit(
        "C",
        ("stopień Celsjusza", "stopnie Celsjusza", "stopni Celsjusza", "stopnia Celsjusza"),
        "stopniach Celsjusza",
        "stopnie Celsjusza",
    ),
    "F": Unit(
        "F",
        (
            "stopień Fahrenheita",
            "stopnie Fahrenheita",
            "stopni Fahrenheita",
            "stopnia Fahrenheita",
        ),
        "stopniach Fahrenheita",
        "stopnie Fahrenheita",
    ),
}

UNIT_PAIRS = (("mi", "km"), ("km", "mi"), ("lb", "kg"), ("kg", "lb"), ("gal", "l"), ("l", "gal"))
UNIT_PAIRS += (("F", "C"), ("C", "F"))

# Polish names a target language in two frames: 'na niemiecki' and 'po niemiecku'.
LANGUAGES: dict[str, tuple[str, str]] = {
    "en": ("angielski", "angielsku"),
    "de": ("niemiecki", "niemiecku"),
    "uk": ("ukraiński", "ukraińsku"),
    "fr": ("francuski", "francusku"),
    "es": ("hiszpański", "hiszpańsku"),
    "it": ("włoski", "włosku"),
}

_STOPWORDS_TEXT = (
    "a aby ale albo ani bez by być był była było były co czy czym czego dla do gdy gdzie "
    "go i ich ile im jak jaka jaki jakie jakiego jakiej jakim jakimi jako je jego jej jest "
    "już kiedy kim kto która które którego której którym który których lub ma mi mnie na "
    "nad nie nim o od oraz po pod przez przy się są ta tak te tego tej tem ten to tu tym u "
    "w we według więc z za ze że"
)
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())

# Times are often said as ordinals ('o osiemnastej' for 18:00), so the readers need these
# forms for the full hours from 9 to 21.
HOURS_FEM_24 = {
    9: "dziewiątej",
    10: "dziesiątej",
    11: "jedenastej",
    12: "dwunastej",
    13: "trzynastej",
    14: "czternastej",
    15: "piętnastej",
    16: "szesnastej",
    17: "siedemnastej",
    18: "osiemnastej",
    19: "dziewiętnastej",
    20: "dwudziestej",
    21: "dwudziestej pierwszej",
}
