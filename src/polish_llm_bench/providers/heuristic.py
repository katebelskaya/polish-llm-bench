"""A rule-based Polish baseline. No LLM: regular expressions, a gazetteer and stem overlap.

It sees exactly what a model sees (the prompt text and the tool schemas) and nothing else, so
its scores are a fair floor for the LLMs. The offline clients answer with it too.

- QA: the context sentence that shares the most stems with the question, minus the words the
  question already contains.
- Summarization: the lead of the act, cut at the requested length.
- Extraction: dates, times, amounts, e-mails, codes and place names, located through the
  field descriptions in the schema.
- Tool calling: the tool whose description shares the most stems with the request, with its
  arguments filled by the same readers; no call when a required argument is missing.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from polish_llm_bench.data import polish as pl
from polish_llm_bench.metrics.text import normalize
from polish_llm_bench.prompts import (
    DOC_END,
    DOC_START,
    EXTRACTION_MARKER,
    PROMPT_TOOLS_HEADER,
    QA_MARKER,
    SCHEMA_HEADER,
    SUMMARY_MARKER,
)
from polish_llm_bench.providers.base import ChatRequest, ChatResponse, ToolCall, ToolSpec

STEM = 4
CITY_FORMS = pl.place_forms(pl.CITIES)
DISTRICT_FORMS = pl.place_forms(pl.ALL_DISTRICTS)
MONTHS = {name: i + 1 for i, name in enumerate(pl.MONTHS_GEN)}
HOURS_WORDS = {word: h for h, word in pl.HOURS_FEM_24.items()}
HOURS_WORDS.update({word: h for h, word in enumerate(pl.HOURS_FEM) if word})
_MONTH_RE = "|".join(pl.MONTHS_GEN)
_ORDINAL_RE = "|".join(sorted(pl.DAY_ORDINALS_GEN, key=len, reverse=True))


class HeuristicProvider:
    """The baseline as a provider: same interface as the SDK adapters."""

    key = "heuristic"

    def __init__(self, spec=None):
        self.spec = spec
        self.client = None
        self.model = "rules"

    def complete(self, request: ChatRequest) -> ChatResponse:
        text, calls = answer(request.system, request.user, list(request.tools or ()))
        # No language model, so no tokens to pay for.
        return ChatResponse(
            text=text, tool_calls=calls, input_tokens=0, output_tokens=0, stop_reason="stop"
        )


def answer(system: str, user: str, tools: list[ToolSpec] | None) -> tuple[str, list[ToolCall]]:
    """Route a prompt to the right reader by its section markers."""
    if QA_MARKER in user and DOC_START in user:
        return answer_qa(_between(user), user.split(QA_MARKER, 1)[1].split("\n")[0]), []
    if user.startswith(SUMMARY_MARKER):
        words = re.search(r"około (\d+) słów", user)
        return lead_summary(_between(user), int(words.group(1)) if words else 300), []
    if EXTRACTION_MARKER in user:
        fields = _parse_schema(user.split(SCHEMA_HEADER, 1)[1].split("\n\n", 1)[0])
        return json.dumps(extract_fields(_between(user), fields), ensure_ascii=False), []
    prompted = PROMPT_TOOLS_HEADER in system
    if prompted:
        tools = _tools_from_prompt(system)
    if tools:
        call = choose_call(system, user, tools)
        if prompted:
            reply = {"tool": call.name, "arguments": call.arguments} if call else {"tool": None}
            if call is None:
                reply["reply"] = "Potrzebuję więcej informacji."
            return json.dumps(reply, ensure_ascii=False), []
        return ("", [call]) if call else ("Potrzebuję więcej informacji.", [])
    return "", []


def _between(text: str) -> str:
    start = text.find(DOC_START)
    end = text.rfind(DOC_END)
    if start < 0 or end < 0:
        return ""
    return text[start + len(DOC_START) : end].strip()


def stems(text: str, size: int = STEM) -> set[str]:
    return {t[:size] for t in normalize(text).split() if t not in pl.STOPWORDS}


def find_places(text: str, forms: dict[str, str]) -> list[str]:
    """Place names in order of appearance, any case form, as nominatives."""
    found = []
    for form, nom in forms.items():
        for m in re.finditer(rf"(?<!\w){re.escape(form)}(?!\w)", text, flags=re.IGNORECASE):
            found.append((m.start(), nom))
    return [nom for _, nom in sorted(found)]


def find_dates(text: str, today: dt.date | None = None) -> list[tuple[int, dt.date]]:
    """Dates written as ISO, DD.MM.YYYY, '15 marca 2026' or 'piętnastego marca 2026'."""
    found = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        found.append((m.start(), (int(m[1]), int(m[2]), int(m[3]))))
    for m in re.finditer(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", text):
        found.append((m.start(), (int(m[3]), int(m[2]), int(m[1]))))
    pattern = rf"\b(\d{{1,2}}|{_ORDINAL_RE}) ({_MONTH_RE})(?: (\d{{4}}))?"
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        day = int(m[1]) if m[1].isdigit() else pl.DAY_ORDINALS_GEN[m[1].lower()]
        month = MONTHS[m[2].lower()]
        if m[3]:
            year = int(m[3])
        elif today is not None:
            year = today.year if (month, day) >= (today.month, today.day) else today.year + 1
        else:
            continue
        found.append((m.start(), (year, month, day)))
    dates = []
    for pos, (y, mth, d) in sorted(found):
        try:
            dates.append((pos, dt.date(y, mth, d)))
        except ValueError:
            continue
    return dates


def find_time(text: str) -> str | None:
    low = text.lower()
    if "w południe" in low:
        return "12:00"
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\b(?!\.\d)", text)
    if m and int(m[1]) < 24:
        return f"{int(m[1]):02d}:{m[2]}"
    later = re.search(r"wieczor|po południu", low) is not None
    m = re.search(r"wpół do (\w+)", low)
    if m and m[1] in HOURS_WORDS:
        hour = HOURS_WORDS[m[1]] - 1
        return f"{hour + 12 if later and hour < 12 else hour:02d}:30"
    for m in re.finditer(r"\bo (\w+(?: pierwszej)?)\b", low):
        if m[1] in HOURS_WORDS:
            hour = HOURS_WORDS[m[1]]
            return f"{hour + 12 if later and hour < 12 else hour:02d}:00"
    m = re.search(r"\b(?:o|godz\.)\s*(\d{1,2})\b(?![:.]\d)", low)
    if m and int(m[1]) < 24:
        hour = int(m[1])
        return f"{hour + 12 if later and hour < 12 else hour:02d}:00"
    return None


_NUMBER = r"\d{1,3}(?:[ \u00a0]\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"


def parse_amount(text: str) -> float | None:
    """The leading amount in `text`: '2 800,00 zł', '2,6 tys. zł', '35 zł 50 gr', 'sto'."""
    m = re.search(rf"({_NUMBER})\s*(tys\.)?", text)
    if m:
        value = float(m[1].replace(" ", "").replace("\u00a0", "").replace(",", "."))
        if m[2]:
            value *= 1000
        grosze = re.match(r"\s*zł\s+(\d{1,2})\s*gr", text[m.end() :])
        if grosze:
            value += int(grosze[1]) / 100
        return value
    return words_number(text)


def words_number(text: str) -> int | None:
    """A number written in words: 'dwadzieścia pięć' -> 25, 'czterech' -> 4."""
    total, seen = 0, False
    for token in normalize(text).split():
        if token in pl.NUMBER_WORDS:
            total += pl.NUMBER_WORDS[token]
            seen = True
        elif seen:
            break
    return total if seen else None


def answer_qa(context: str, question: str) -> str:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
    if not sentences:
        return ""
    asked = stems(question)
    best = max(sentences, key=lambda s: len(asked & stems(s)))
    words = best.split()
    keep = [normalize(w)[:STEM] not in asked for w in words]
    runs, start = [], None
    for i, flag in enumerate([*keep, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    if not runs:
        return best
    a, b = max(runs, key=lambda r: (min(r[1] - r[0], 8), -r[0]))
    span = words[a : min(b, a + 8)]
    while span and normalize(span[0]) in pl.STOPWORDS:
        span = span[1:]
    return " ".join(span).strip(" ,.;:–-()") or best


_ACT_TITLE = re.compile(r"^(ROZPORZĄDZENIE|DYREKTYWA|DECYZJA|UMOWA|REGULAMIN|POROZUMIENIE)")


def lead_summary(document: str, words: int) -> str:
    lines = document.split("\n")
    start = next((i for i, line in enumerate(lines) if _ACT_TITLE.match(line.strip())), 0)
    tokens = " ".join(lines[start:]).split()
    return " ".join(tokens[:words])


def _parse_schema(block: str) -> dict[str, dict]:
    fields = {}
    for line in block.splitlines():
        m = re.match(r"- (\w+) \(([^)]*)\): (.*)", line.strip())
        if not m:
            continue
        name, kind, description = m.groups()
        spec: dict[str, Any] = {"type": kind, "description": description}
        if kind.startswith("jedna z wartości:"):
            spec = {"type": "enum", "values": kind.split(":", 1)[1].strip().split(" | ")}
            spec["description"] = description
        fields[name] = spec
    return fields


KEYWORD_STEM = 5


def _keyword_positions(document: str, description: str) -> list[int]:
    """Where the content words of a field description occur in the document (5-letter stems,
    so 'miesięczny' does not match 'mieszkanie')."""
    wanted = {s for s in stems(description, KEYWORD_STEM) if len(s) >= KEYWORD_STEM}
    positions = []
    for m in re.finditer(r"\w+", document):
        if m.group(0).lower()[:KEYWORD_STEM] in wanted:
            positions.append(m.end())
    return positions


def _after_keyword(document: str, description: str, reader, window: int = 60):
    for pos in _keyword_positions(document, description):
        value = reader(document[pos : pos + window])
        if value is not None:
            return value
    return None


def _read_integer(snippet: str) -> int | None:
    m = re.search(r"\d+", snippet)
    if m:
        return int(m.group(0))
    return words_number(snippet)


def _read_amount(snippet: str) -> float | None:
    if not re.search(rf"({_NUMBER})|\b(sto|dwieście|pięćdziesiąt)\b", snippet):
        return None
    return parse_amount(snippet)


def _read_upper_amount(snippet: str) -> float | None:
    """The upper end of a range ('12 000–16 000 zł', 'od 9 do 11 tys. zł')."""
    m = re.search(rf"({_NUMBER})\s*(?:–|-|do)\s*({_NUMBER})\s*(tys\.)?", snippet)
    if not m:
        return None
    return parse_amount(m.group(2) + (" tys." if m.group(3) else ""))


def extract_fields(document: str, fields: dict[str, dict]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    low = document.lower()
    dates = find_dates(document)
    for name, spec in fields.items():
        kind, description = spec["type"], spec.get("description", "")
        value: Any = None
        if kind == "enum":
            scores = [(len(stems(v) & stems(document)), v) for v in spec["values"]]
            best = max(scores)
            value = best[1] if best[0] > 0 else None
        elif kind == "date":
            if dates:
                if re.search(r"\bod\b|kiedy", description):
                    later = [
                        d for pos, d in dates if " od " in document[max(0, pos - 25) : pos + 1]
                    ]
                    value = (later or [dates[0][1]])[0].isoformat()
                elif re.search(r"termin|\bdo\b", description):
                    later = [d for pos, d in dates if " do " in document[max(0, pos - 6) : pos + 1]]
                    value = (later or [dates[-1][1]])[0].isoformat()
                else:
                    value = dates[0][1].isoformat()
        elif kind == "time":
            value = find_time(document)
        elif kind == "number":
            if "wolny" in description and re.search(r"wstęp wolny|bezpłatn", low):
                value = 0.0
            elif "metrach" in description:
                m = re.search(rf"({_NUMBER})\s*(m²|m2|mkw|metr)", document)
                value = parse_amount(m.group(1)) if m else None
            elif "górna" in description:
                value = _after_keyword(document, description, _read_upper_amount)
            else:
                value = _after_keyword(document, description, _read_amount)
        elif kind == "integer":
            if "pokoi" in description:
                adjective = next((n for w, n in pl.ROOM_ADJECTIVES.items() if w in low), None)
                before = re.search(r"(\w+) (?:pokoje|pokoi|pokój)\b", low)
                counted = _read_integer(before.group(1)) if before else None
                value = adjective or counted
                if value is None:
                    value = _after_keyword(document, "pokoi pokoje", _read_integer, 25)
            else:
                value = _after_keyword(document, description, _read_integer, 30)
        elif kind == "boolean":
            positions = _keyword_positions(document, description)
            if positions:
                around = low[max(0, positions[0] - 40) : positions[0] + 10]
                value = not re.search(r"\bbez\b|\bnie\b", around)
        elif "dzielnic" in description:
            places = find_places(document, DISTRICT_FORMS)
            value = places[0] if places else None
        elif "miast" in description:
            places = find_places(document, CITY_FORMS)
            value = places[0] if places else None
        elif "e-mail" in description:
            m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", document)
            value = m.group(0) if m else None
        elif "numer" in description:
            m = re.search(r"\b[A-Z]{2}[A-Z0-9]*-[A-Z0-9-]*\d\b", document)
            value = m.group(0) if m else None
        else:
            m = re.search(r"„([^”]+)”", document)
            value = m.group(1) if m else _labeled_value(document, description)
        result[name] = value
    return result


def _labeled_value(document: str, description: str) -> str | None:
    """'Produkt: ekspres do kawy' for a field described as 'nazwa produktu'."""
    wanted = stems(description)
    for line in document.splitlines():
        if ":" in line:
            label, value = line.split(":", 1)
            value = value.strip().split(". ")[0].rstrip(".")
            if stems(label) & wanted and value:
                return value
    return None


def _tools_from_prompt(system: str) -> list[ToolSpec]:
    block = system.split(PROMPT_TOOLS_HEADER, 1)[1].strip().split("\n", 1)[0]
    try:
        tools = json.loads(block)
    except json.JSONDecodeError:
        return []
    return [ToolSpec(t["name"], t.get("description", ""), t.get("parameters", {})) for t in tools]


def _today(system: str) -> dt.date:
    m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", system)
    return dt.date.fromisoformat(m.group(1)) if m else dt.date(2026, 1, 1)


def relative_date(text: str, today: dt.date) -> dt.date | None:
    low = text.lower()
    m = re.search(r"najbliższ\w* (\w+)", low)
    if m and m[1] in pl.WEEKDAYS_ACC:
        ahead = (pl.WEEKDAYS_ACC.index(m[1]) - today.weekday()) % 7 or 7
        return today + dt.timedelta(days=ahead)
    for phrase, days in (("pojutrze", 2), ("jutro", 1), ("za tydzień", 7), ("dzisiaj", 0)):
        if re.search(rf"\b{phrase}\b", low):
            return today + dt.timedelta(days=days)
    if re.search(r"\bdziś\b", low):
        return today
    dates = find_dates(text, today)
    return dates[0][1] if dates else None


def _tool_stems(tool: ToolSpec) -> set[str]:
    words = stems(tool.description)
    for spec in tool.parameters.get("properties", {}).values():
        for value in spec.get("enum", []):
            if len(value) > 3:
                words |= stems(value)
    return words - {"miast", "mias", "wska", "dzie"}


def _unit_codes(text: str) -> list[str]:
    found = []
    low = text.lower()
    for code, unit in pl.UNITS.items():
        forms = {*unit.forms, unit.loc_pl, unit.acc_pl}
        if code in ("km", "kg"):
            forms.add(code)
        for form in forms:
            for m in re.finditer(rf"(?<!\w){re.escape(form.lower())}(?!\w)", low):
                found.append((m.start(), code))
    ordered = []
    for _, code in sorted(found):
        if code not in ordered:
            ordered.append(code)
    return ordered


def _language(text: str) -> str | None:
    low = text.lower()
    for code, (acc, adv) in pl.LANGUAGES.items():
        if re.search(rf"\b(na {acc}|po {adv})\b", low):
            return code
    return None


def _free_text(request: str, name: str) -> str | None:
    if name == "restaurant":
        m = re.search(r"restauracji ((?:[A-ZĄĆĘŁŃÓŚŹŻ]\w*\s?)+(?:Na \w+)?)", request)
        return m.group(1).strip() if m else None
    if "żeby " in request:
        return request.split("żeby ", 1)[1].rstrip(".?! ")
    if ":" in request:
        tail = request.split(":", 1)[1].strip()
        return tail.split(",")[0].strip(' „”"?!.') if name in ("title", "text") else tail
    return None


def _duration(text: str) -> int | None:
    low = text.lower()
    m = re.search(r"(\d+) minut", low)
    if m:
        return int(m.group(1))
    for phrase, minutes in (("półtorej godziny", 90), ("pół godziny", 30), ("dwie godziny", 120)):
        if phrase in low:
            return minutes
    return 60 if re.search(r"\bgodzinę\b", low) else None


def _arg_kind(name: str, spec: dict) -> str:
    """What an argument holds, read from the schema a model sees (types and descriptions)."""
    description = spec.get("description", "")
    if "enum" in spec:
        return "enum"
    if "RRRR-MM-DD" in description:
        return "date"
    if "GG:MM" in description:
        return "time"
    if spec.get("type") in ("integer", "number"):
        return spec["type"]
    if "miasta" in description.lower() or name == "city":
        return "city"
    return "text"


def _fill(tool: ToolSpec, request: str, today: dt.date) -> dict | None:
    props = tool.parameters.get("properties", {})
    required = tool.parameters.get("required", [])
    args: dict[str, Any] = {}
    for name, spec in props.items():
        rule = _arg_kind(name, spec)
        value: Any = None
        if rule == "enum":
            if name == "target_language":
                value = _language(request)
            elif name in ("from_unit", "to_unit"):
                codes = _unit_codes(request)
                index = 0 if name == "from_unit" else 1
                value = codes[index] if len(codes) > index else None
            else:
                present = stems(request)
                value = next((v for v in spec["enum"] if stems(v) & present), None)
        elif rule == "date":
            day = relative_date(request, today)
            value = day.isoformat() if day else None
        elif rule == "time":
            value = find_time(request)
        elif rule == "integer":
            if name == "duration_minutes":
                value = _duration(request)
            else:
                m = re.search(r"dla (\d+) osób", request)
                value = int(m.group(1)) if m else words_number(request.split("dla ")[-1])
                if value is None:
                    value = words_number(request.split(" na ")[-1])
        elif rule == "number":
            m = re.search(r"\d+(?:,\d+)?", request)
            value = float(m.group(0).replace(",", ".")) if m else None
        elif rule == "city":
            places = find_places(request, CITY_FORMS)
            value = places[0] if places else None
        else:
            value = _free_text(request, name)
        if value is not None:
            args[name] = value
    if any(name not in args for name in required):
        return None
    return args


def choose_call(system: str, request: str, tools: list[ToolSpec]) -> ToolCall | None:
    words = stems(request)
    scored = sorted(
        ((len(_tool_stems(t) & words), -i, t) for i, t in enumerate(tools)),
        key=lambda s: (s[0], s[1]),
        reverse=True,
    )
    if not scored or scored[0][0] == 0:
        return None
    tool = scored[0][2]
    args = _fill(tool, request, _today(system))
    return ToolCall(tool.name, args) if args is not None else None
