"""Synthetic Polish documents with gold fields for the extraction task.

Four document types, ten documents each. Every value appears in the text in a form a careful
reader of Polish can recover: city and district names in the locative, dates in words or
numbers, prices with Polish grouping and decimal commas, counts as words, facts stated
indirectly ("kaucja w wysokości dwumiesięcznego czynszu"). All names are fictional and every
e-mail address uses the reserved `.example` domain.
"""

from __future__ import annotations

import datetime as dt
import random
import re

from polish_llm_bench.data import polish as pl

SEED = 2026
DOCS_PER_TYPE = 10

SCHEMAS: dict[str, dict] = {
    "event": {
        "description": "Ogłoszenie o wydarzeniu",
        "fields": {
            "event_name": {"type": "string", "description": "nazwa wydarzenia"},
            "city": {"type": "city", "description": "miasto wydarzenia, w mianowniku"},
            "date": {"type": "date", "description": "data wydarzenia"},
            "start_time": {"type": "time", "description": "godzina rozpoczęcia"},
            "price_pln": {
                "type": "number",
                "description": "cena udziału w złotych; 0, jeśli wstęp jest wolny",
            },
            "contact_email": {"type": "string", "description": "adres e-mail do zapisów"},
            "max_participants": {
                "type": "integer",
                "description": "maksymalna liczba uczestników",
            },
        },
    },
    "rental": {
        "description": "Ogłoszenie o wynajmie mieszkania",
        "fields": {
            "city": {"type": "city", "description": "miasto, w mianowniku"},
            "district": {"type": "city", "description": "dzielnica, w mianowniku"},
            "area_m2": {"type": "number", "description": "powierzchnia w metrach kwadratowych"},
            "rooms": {"type": "integer", "description": "liczba pokoi"},
            "rent_pln": {"type": "number", "description": "miesięczny czynsz najmu w złotych"},
            "deposit_pln": {"type": "number", "description": "kaucja w złotych"},
            "available_from": {"type": "date", "description": "od kiedy mieszkanie jest wolne"},
            "pets_allowed": {"type": "boolean", "description": "czy zwierzęta są akceptowane"},
        },
    },
    "job": {
        "description": "Oferta pracy",
        "fields": {
            "position": {"type": "string", "description": "nazwa stanowiska"},
            "city": {"type": "city", "description": "miasto biura, w mianowniku"},
            "work_mode": {
                "type": "enum",
                "values": ["zdalna", "hybrydowa", "stacjonarna"],
                "description": "tryb pracy",
            },
            "salary_min_pln": {"type": "number", "description": "dolna granica wynagrodzenia"},
            "salary_max_pln": {"type": "number", "description": "górna granica wynagrodzenia"},
            "contract_type": {
                "type": "enum",
                "values": ["umowa o pracę", "B2B", "umowa zlecenie"],
                "description": "forma zatrudnienia",
            },
            "application_deadline": {"type": "date", "description": "termin nadsyłania zgłoszeń"},
        },
    },
    "service": {
        "description": "Zgłoszenie reklamacyjne lub serwisowe",
        "fields": {
            "product": {"type": "string", "description": "nazwa produktu"},
            "serial_number": {"type": "string", "description": "numer seryjny"},
            "purchase_date": {"type": "date", "description": "data zakupu"},
            "requested_resolution": {
                "type": "enum",
                "values": ["naprawa", "wymiana", "zwrot"],
                "description": "czego oczekuje klient",
            },
            "pickup_city": {
                "type": "city",
                "description": "miasto, z którego kurier ma odebrać urządzenie, w mianowniku",
            },
        },
    },
}

EVENT_NAMES = (
    "Warsztaty fotografii przyrodniczej",
    "Wieczór gier planszowych",
    "Turniej szachowy dla amatorów",
    "Kurs pieczenia chleba na zakwasie",
    "Spotkanie miłośników astronomii",
    "Warsztaty ceramiki dla początkujących",
    "Koncert muzyki kameralnej",
    "Festiwal ogrodów społecznych",
    "Maraton czytania poezji",
    "Warsztaty programowania dla dzieci",
    "Pokaz filmów przyrodniczych",
    "Rajd rowerowy po parkach miejskich",
)
ORGANIZERS = (
    ("Fundacja Zielony Most", "zielony-most"),
    ("Stowarzyszenie Dobre Sąsiedztwo", "dobre-sasiedztwo"),
    ("Klub Szachowy Wieża", "klub-wieza"),
    ("Dom Kultury Pod Kasztanem", "pod-kasztanem"),
    ("Pracownia Glina i Ogień", "glina-i-ogien"),
    ("Koło Astronomiczne Perseidy", "perseidy"),
)
# A poster names the venue in the nominative; a sentence needs the locative.
VENUES = (
    ("Sala widowiskowa domu kultury", "w sali widowiskowej domu kultury"),
    ("Ogród społeczny, ul. Lipowa 12", "w ogrodzie społecznym przy ul. Lipowej 12"),
    ("Biblioteka miejska, sala nr 3", "w bibliotece miejskiej (sala nr 3)"),
    ("Pracownia, ul. Ogrodowa 5", "w pracowni przy ul. Ogrodowej 5"),
    ("Galeria na parterze ratusza", "w galerii na parterze ratusza"),
)
EVENT_PRICES = (0, 0, 20, 25, 35.5, 40, 49.99, 50, 60, 100, 120, 150, 200)
CAPACITIES = (12, 15, 20, 25, 30, 40, 50)

POSITIONS = (
    "Analityk danych",
    "Programista Python",
    "Specjalista ds. marketingu internetowego",
    "Grafik komputerowy",
    "Tester oprogramowania",
    "Administrator systemów Linux",
    "Kierownik projektu IT",
    "Inżynier DevOps",
    "Redaktor treści",
    "Specjalista ds. obsługi klienta",
)
COMPANIES = ("Kodolab", "Datownia", "Pikselarnia", "Chmurnik", "Algorytmia", "Bajtownia")
SALARIES = ((9000, 11000), (12000, 16000), (15500, 19000), (7000, 8500), (18000, 24000))

PRODUCTS = (
    "ekspres do kawy Ziarenko X2",
    "pralka Fala 700",
    "odkurzacz Wicher S3",
    "czajnik elektryczny Bąbel 2",
    "laptop Kreska 14",
    "słuchawki Cisza Pro",
    "robot kuchenny Mikser M5",
    "drukarka Tusz 300",
)
DEFECTS = (
    "Urządzenie przestało działać po trzech tygodniach.",
    "Urządzenie wyłącza się samo po kilku minutach pracy.",
    "Obudowa pękła przy zwykłym użytkowaniu.",
    "Przycisk zasilania nie reaguje.",
)
RESOLUTION_PHRASES = {
    "naprawa": (
        "Proszę o bezpłatną naprawę w ramach gwarancji.",
        "Wnoszę o naprawę urządzenia.",
    ),
    "wymiana": (
        "Oczekuję wymiany na nowy, sprawny egzemplarz.",
        "Proszę o wymianę towaru na nowy.",
    ),
    "zwrot": (
        "Odstępuję od umowy i proszę o zwrot pieniędzy.",
        "Proszę o zwrot zapłaconej kwoty.",
    ),
}
RESOLUTION_FORM = {"naprawa": "naprawa", "wymiana": "wymiana", "zwrot": "zwrot pieniędzy"}

AREA_FORMS = ("metr kwadratowy", "metry kwadratowe", "metrów kwadratowych", "metra kwadratowego")


def _date_between(rng: random.Random, start: dt.date, end: dt.date) -> dt.date:
    return start + dt.timedelta(days=rng.randrange((end - start).days + 1))


def _date_phrase(rng: random.Random, d: dt.date, style: int | None = None) -> str:
    """A date as Polish text in one of four styles: '14 marca 2026 r.', '14.03.2026',
    'w sobotę 14 marca 2026 roku', 'czternastego marca 2026 r.'."""
    style = rng.randrange(4) if style is None else style
    if style == 0:
        return pl.date_words(d)
    if style == 1:
        return pl.date_numeric(d)
    if style == 2:
        return f"{pl.weekday_after_w(d.weekday())} {pl.date_words(d, 'roku')}"
    return pl.date_ordinal_words(d)


def _price_sentence(rng: random.Random, price: float) -> str:
    if price == 0:
        return rng.choice(("Wstęp wolny.", "Udział jest bezpłatny."))
    if price != int(price):
        zl, gr = f"{price:.2f}".split(".")
        return rng.choice(
            (
                f"Wejściówka kosztuje {zl} zł {gr} gr.",
                f"Koszt udziału: {pl.money_pl(price)} zł od osoby.",
            )
        )
    if price in (50, 100, 150, 200) and rng.random() < 0.5:
        return f"Opłata wynosi {pl.cardinal_nom(int(price))} złotych."
    return rng.choice(
        (
            f"Bilety w cenie {pl.money_pl(price)} zł.",
            f"Koszt udziału: {pl.money_pl(price, decimals=True)} zł od osoby.",
        )
    )


def _capacity_sentence(rng: random.Random, cap: int | None) -> str:
    if cap is None:
        return ""
    return rng.choice(
        (
            f"Liczba miejsc ograniczona do {cap} osób. ",
            f"Maksymalnie {pl.cardinal_nom(cap)} osób. ",
            f"Obowiązuje limit {cap} uczestników. ",
        )
    )


def _event(rng: random.Random, idx: int) -> dict:
    name = EVENT_NAMES[idx % len(EVENT_NAMES)]
    org, slug = rng.choice(ORGANIZERS)
    city = rng.choice(pl.CITIES)
    venue_nom, venue_loc = rng.choice(VENUES)
    day = _date_between(rng, dt.date(2026, 2, 1), dt.date(2026, 11, 30))
    hour = rng.choice((10, 11, 12, 16, 17, 18, 19))
    minute = rng.choice((0, 0, 30))
    price = rng.choice(EVENT_PRICES)
    cap = rng.choice((*CAPACITIES, None, None, None))
    email = f"{rng.choice(('zapisy', 'kontakt', 'info', 'biuro'))}@{slug}.example"
    hhmm = f"{hour:02d}:{minute:02d}"
    # Distractors a careful reader resolves: the organizer's home city, the registration
    # deadline and the time the doors open.
    home = rng.choice([c for c in pl.CITIES if c != city])
    signup_end = day - dt.timedelta(days=rng.randrange(3, 15))
    doors = dt.datetime(2026, 1, 1, hour, minute) - dt.timedelta(minutes=30)
    template = idx % 3
    if template == 0:
        if rng.random() < 0.5:
            time_part = (
                f"Drzwi otwieramy o {doors.hour}:{doors.minute:02d}, "
                f"a początek zaplanowano na {hour}:{minute:02d}."
            )
        elif minute == 0:
            time_part = f"Początek o {pl.HOURS_FEM_24[hour]}."
        else:
            time_part = f"Początek o godz. {hour}:{minute:02d}."
        text = (
            f"{org} z {home.gen} zaprasza na wydarzenie „{name}”, które odbędzie się "
            f"{_date_phrase(rng, day)} {venue_loc} {city.in_}. {time_part} "
            f"{_price_sentence(rng, price)} {_capacity_sentence(rng, cap)}"
            f"Zapisy i pytania: {email}."
        )
    elif template == 1:
        time_txt = f"{hour}.{minute:02d}" if rng.random() < 0.5 else hhmm
        date_txt = _date_phrase(rng, day, style=rng.choice((0, 1, 3)))
        text = (
            f"Zapisy trwają do {_date_phrase(rng, signup_end, style=rng.choice((0, 1)))}. "
            f"Zapraszamy na „{name}”! Termin: {date_txt}, start o {time_txt}, "
            f"{venue_loc} {city.in_}. {_price_sentence(rng, price)} "
            f"{_capacity_sentence(rng, cap)}Chętnych prosimy o wiadomość na adres {email}."
        )
    else:
        lines = [
            "OGŁOSZENIE",
            name,
            f"Zapisy do: {pl.date_numeric(signup_end)}",
            f"Kiedy: {_date_phrase(rng, day, style=rng.choice((0, 1)))}, godz. {hhmm}",
            f"Gdzie: {venue_nom}, {city.nom}",
            _price_sentence(rng, price),
        ]
        if cap is not None:
            lines.append(_capacity_sentence(rng, cap).strip())
        lines.append(f"Organizator: {org}. Kontakt: {email}")
        text = "\n".join(lines)
    gold = {
        "event_name": name,
        "city": city.nom,
        "date": day.isoformat(),
        "start_time": hhmm,
        "price_pln": float(price),
        "contact_email": email,
        "max_participants": cap,
    }
    return {"doc_type": "event", "document": text, "gold": gold}


def _rent_phrase(rng: random.Random, rent: int) -> str:
    if rent % 100 == 0 and rng.random() < 0.3:
        thousands = rent / 1000
        return f"{pl.number_pl(thousands)} tys. zł"
    return rng.choice((f"{pl.money_pl(rent)} zł", f"{pl.money_pl(rent, decimals=True)} zł"))


def _rooms_phrase(rooms: int) -> str:
    return {1: "jeden pokój", 2: "dwa pokoje", 3: "trzy pokoje", 4: "cztery pokoje"}[rooms]


def _rental(rng: random.Random, idx: int) -> dict:
    city_nom = rng.choice(sorted(pl.DISTRICTS))
    city = pl.CITY_BY_NOM[city_nom]
    district = rng.choice(pl.DISTRICTS[city_nom])
    rooms = rng.choice((1, 2, 2, 3, 3, 4))
    area = round(
        rng.uniform(24, 30) if rooms == 1 else rng.uniform(34 + 9 * rooms, 44 + 12 * rooms)
    )
    area = area + 0.5 if rng.random() < 0.3 else float(area)
    rent = rng.randrange(1800, 5200, 50) if rng.random() < 0.6 else rng.randrange(2000, 5000, 100)
    deposit_kind = rng.choice(("explicit", "explicit", "one", "two", None))
    deposit = {
        "explicit": float(rng.randrange(2000, 6001, 500)),
        "one": float(rent),
        "two": float(2 * rent),
        None: None,
    }[deposit_kind]
    pets = rng.choice((True, False, None))
    available = _date_between(rng, dt.date(2026, 3, 1), dt.date(2026, 10, 1))
    area_txt = pl.number_pl(area)
    template = idx % 3

    deposit_sentence = {
        "explicit": f"Kaucja: {pl.money_pl(deposit or 0)} zł. ",
        "one": "Kaucja w wysokości jednomiesięcznego czynszu. ",
        "two": "Kaucja w wysokości dwumiesięcznego czynszu. ",
        None: "",
    }[deposit_kind]
    pets_sentence = {
        True: rng.choice(("Zwierzęta mile widziane. ", "Akceptujemy małe zwierzęta. ")),
        False: rng.choice(("Bez zwierząt. ", "Właściciel nie zgadza się na zwierzęta. ")),
        None: "",
    }[pets]
    avail = _date_phrase(rng, available, style=rng.choice((0, 1, 3)))
    # Distractors: service charges next to the rent, the posting date, a balcony's area.
    fees = rng.choice((250, 300, 350, 400, 450, 500))
    posted = available - dt.timedelta(days=rng.randrange(10, 40))
    balcony = rng.choice((4, 5, 6, 8))

    if template == 0:
        kind = "Kawalerka" if rooms == 1 else "Mieszkanie"
        rooms_txt = "" if rooms == 1 else f", {_rooms_phrase(rooms)}"
        text = (
            f"Do wynajęcia: {kind.lower()} {city.in_}, {district.in_}{rooms_txt}, "
            f"{area_txt} {rng.choice(('m²', 'm2', 'mkw.'))}. "
            f"Czynsz: {_rent_phrase(rng, rent)} miesięcznie + opłaty administracyjne {fees} zł. "
            f"{deposit_sentence}{pets_sentence}Mieszkanie dostępne od {avail}."
        )
    elif template == 1:
        lines = [
            f"Ogłoszenie z {pl.date_numeric(posted)}",
            f"Wynajmę mieszkanie: {city.nom}, {district.nom}",
            f"• powierzchnia: {area_txt} m²",
            f"• liczba pokoi: {rooms}",
            f"• opłaty administracyjne: {fees} zł/mies.",
            f"• czynsz najmu: {_rent_phrase(rng, rent)}/mies.",
        ]
        if deposit_sentence:
            lines.append(f"• {deposit_sentence.strip().rstrip('.').lower()}")
        lines.append(f"• dostępne od: {avail}")
        if pets_sentence:
            lines.append(pets_sentence.strip())
        text = "\n".join(lines)
    else:
        if rooms == 1:
            rooms_txt = "jest to kawalerka"
        else:
            adjective = {2: "dwupokojowe", 3: "trzypokojowe", 4: "czteropokojowe"}[rooms]
            rooms_txt = f"jest {adjective}"
        area_noun = pl.plural_form(area, AREA_FORMS)
        text = (
            f"Mam do wynajęcia mieszkanie {city.in_}, dokładnie {district.in_}. "
            f"Ma {area_txt} {area_noun} i {rooms_txt}, do tego balkon {balcony} m². "
            f"Za wynajem biorę {_rent_phrase(rng, rent)} miesięcznie, a media to około "
            f"{fees} zł. {deposit_sentence}{pets_sentence}Można się wprowadzać od {avail}."
        )
    gold = {
        "city": city.nom,
        "district": district.nom,
        "area_m2": float(area),
        "rooms": rooms,
        "rent_pln": float(rent),
        "deposit_pln": deposit,
        "available_from": available.isoformat(),
        "pets_allowed": pets,
    }
    return {"doc_type": "rental", "document": text.strip(), "gold": gold}


def _salary_phrase(rng: random.Random, low: int, high: int, contract: str) -> str:
    if low % 1000 == 0 and high % 1000 == 0 and rng.random() < 0.4:
        return f"od {low // 1000} do {high // 1000} tys. zł brutto miesięcznie"
    if contract == "B2B":
        return f"{pl.money_pl(low)} – {pl.money_pl(high)} PLN netto + VAT"
    return rng.choice(
        (
            f"od {pl.money_pl(low)} do {pl.money_pl(high)} zł brutto miesięcznie",
            f"{pl.money_pl(low)}–{pl.money_pl(high)} zł brutto",
        )
    )


def _job(rng: random.Random, idx: int) -> dict:
    position = POSITIONS[idx % len(POSITIONS)]
    company = rng.choice(COMPANIES)
    city = rng.choice(pl.CITIES)
    mode = rng.choice(("zdalna", "hybrydowa", "stacjonarna"))
    contract = rng.choice(("umowa o pracę", "B2B", "umowa zlecenie"))
    low, high = rng.choice(SALARIES)
    deadline = _date_between(rng, dt.date(2026, 2, 1), dt.date(2026, 12, 15))
    # Distractors: the head office in another city, the publication date, a yearly bonus.
    head_office = rng.choice([c for c in pl.CITIES if c != city])
    published = deadline - dt.timedelta(days=rng.randrange(14, 45))
    bonus = rng.choice((2000, 3000, 5000))
    template = idx % 3
    salary = _salary_phrase(rng, low, high, contract)
    if template == 0:
        mode_txt = {
            "zdalna": "praca w pełni zdalna",
            "hybrydowa": "praca hybrydowa: dwa dni w tygodniu w biurze",
            "stacjonarna": "praca stacjonarna w biurze",
        }[mode]
        contract_txt = {
            "umowa o pracę": "umowę o pracę",
            "B2B": "współpracę w formie B2B",
            "umowa zlecenie": "umowę zlecenie",
        }[contract]
        text = (
            f"{company} Sp. z o.o. z siedzibą {head_office.in_} zatrudni osobę na stanowisko: "
            f"{position}. Miejsce pracy: {city.nom} ({mode_txt}). Oferujemy {contract_txt}, "
            f"wynagrodzenie {salary} i premię roczną do {pl.money_pl(bonus)} zł. "
            f"CV prosimy przesyłać do {_date_phrase(rng, deadline, style=rng.choice((0, 3)))}."
        )
    elif template == 1:
        mode_txt = {"zdalna": "w pełni zdalnie", "hybrydowa": "hybrydowo"}.get(mode, "stacjonarnie")
        contract_txt = {"umowa o pracę": "UoP", "B2B": "B2B", "umowa zlecenie": "umowa zlecenie"}[
            contract
        ]
        text = (
            f"Ogłoszenie z {pl.date_numeric(published)}. Szukamy osoby na stanowisko "
            f"{position}! Centrala firmy jest {head_office.in_}, a zespół pracuje {mode_txt} "
            f"i ma biuro {city.in_}. Widełki: {salary} ({contract_txt}). "
            f"Zgłoszenia przyjmujemy do {pl.date_numeric(deadline)}."
        )
    else:
        mode_txt = {"zdalna": "zdalny", "hybrydowa": "hybrydowy", "stacjonarna": "stacjonarny"}[
            mode
        ]
        contract_txt = {
            "umowa o pracę": "umowa o pracę",
            "B2B": "kontrakt B2B",
            "umowa zlecenie": "umowa zlecenie",
        }[contract]
        text = "\n".join(
            (
                f"OFERTA PRACY: {position}",
                f"Firma: {company} Sp. z o.o.",
                f"Siedziba firmy: {head_office.nom}",
                f"Lokalizacja biura: {city.nom}",
                f"Tryb pracy: {mode_txt}",
                f"Forma zatrudnienia: {contract_txt}",
                f"Wynagrodzenie: {salary}",
                f"Termin nadsyłania zgłoszeń: {_date_phrase(rng, deadline, style=0)}",
            )
        )
    gold = {
        "position": position,
        "city": city.nom,
        "work_mode": mode,
        "salary_min_pln": float(low),
        "salary_max_pln": float(high),
        "contract_type": contract,
        "application_deadline": deadline.isoformat(),
    }
    return {"doc_type": "job", "document": text, "gold": gold}


def _serial(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUWXZ") for _ in range(2))
    style = rng.randrange(3)
    if style == 0:
        return f"{letters}-{rng.randrange(10000, 99999)}"
    if style == 1:
        return f"{letters}-2025-{rng.randrange(100, 999):05d}"
    return f"{letters}{rng.randrange(10, 99)}-{rng.randrange(10000, 99999)}"


def _service(rng: random.Random, idx: int) -> dict:
    product = PRODUCTS[idx % len(PRODUCTS)]
    serial = _serial(rng)
    bought = _date_between(rng, dt.date(2025, 6, 1), dt.date(2026, 9, 30))
    resolution = rng.choice(("naprawa", "wymiana", "zwrot"))
    pickup = rng.choice((*pl.CITIES[:12], None, None, None, None))
    defect = rng.choice(DEFECTS)
    resolution_txt = rng.choice(RESOLUTION_PHRASES[resolution])
    verb = rng.choice(("Urządzenie kupiłem", "Urządzenie kupiłam", "Urządzenie kupiliśmy"))
    # Distractors: the shop's city (not the pickup city) and the day the fault appeared.
    shop = rng.choice([c for c in pl.CITIES[:12] if c != pickup])
    broke = bought + dt.timedelta(days=rng.randrange(20, 200))
    pickup_txt = ""
    if pickup is not None:
        pickup_txt = rng.choice(
            (
                f" Proszę o odbiór kurierem z {pickup.gen}.",
                f" Urządzenie jest do odebrania spod mojego adresu {pickup.in_}.",
            )
        )
    template = idx % 3
    if template == 0:
        text = (
            f"Reklamacja\nDotyczy: {product}, numer seryjny {serial}.\n"
            f"Od {_date_phrase(rng, broke, style=1)} urządzenie nie działa poprawnie. "
            f"{verb} {_date_phrase(rng, bought, style=rng.choice((0, 3)))} w sklepie "
            f"stacjonarnym {shop.in_}. {defect} {resolution_txt}{pickup_txt}"
        )
    elif template == 1:
        text = (
            f"Dzień dobry, piszę w sprawie produktu kupionego w Państwa sklepie {shop.in_}: "
            f"{product} (nr seryjny: {serial}). Data zakupu: {pl.date_numeric(bought)}. "
            f"Usterkę zauważyłem {_date_phrase(rng, broke, style=0)}. {defect} "
            f"{resolution_txt}{pickup_txt} Pozdrawiam."
        )
    else:
        lines = [
            "ZGŁOSZENIE SERWISOWE",
            f"Produkt: {product}",
            f"Nr seryjny: {serial}",
            f"Data wystąpienia usterki: {pl.date_numeric(broke)}",
            f"Data zakupu: {pl.date_numeric(bought)}",
            f"Miejsce zakupu: sklep {shop.in_}",
            f"Opis usterki: {defect}",
            f"Oczekiwane rozwiązanie: {RESOLUTION_FORM[resolution]}",
        ]
        if pickup is not None:
            lines.append(f"Odbiór kurierem z: {pickup.gen}")
        text = "\n".join(lines)
    gold = {
        "product": product,
        "serial_number": serial,
        "purchase_date": bought.isoformat(),
        "requested_resolution": resolution,
        "pickup_city": pickup.nom if pickup else None,
    }
    return {"doc_type": "service", "document": text, "gold": gold}


BUILDERS = {"event": _event, "rental": _rental, "job": _job, "service": _service}


def _tidy(text: str) -> str:
    """Collapse the double spaces that optional sentences leave behind, and the double full
    stop after a closing abbreviation ('2026 r.' at the end of a sentence)."""
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.strip().split("\n")]
    return re.sub(r"(?<!\.)\.\.(?!\.)", ".", "\n".join(lines))


def generate(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    docs = []
    for doc_type, build in BUILDERS.items():
        for idx in range(DOCS_PER_TYPE):
            doc = build(rng, idx)
            doc["document"] = _tidy(doc["document"])
            docs.append({"id": f"ext-{doc_type}-{idx + 1:02d}", **doc})
    return docs
