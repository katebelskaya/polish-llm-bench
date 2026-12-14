"""Build the two real-data samples from pinned upstream files.

Both upstream files are downloaded at a fixed revision and checked against a known SHA-256, so
the samples in `data/` can be rebuilt byte for byte (`plbench data fetch --check`).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from polish_llm_bench.data.io import sha256_file


@dataclass(frozen=True)
class Upstream:
    name: str
    repo: str
    revision: str
    path: str
    sha256: str
    license: str
    homepage: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def local_name(self) -> str:
        return f"{self.repo.replace('/', '__')}__{self.path.replace('/', '__')}"


POQUAD = Upstream(
    name="PoQuAD",
    repo="clarin-pl/poquad",
    revision="a60f228d836fbbf990d11b4590c60b3e7f2aec2d",
    path="poquad-dev.json",
    sha256="4cc6579a8cecd6ccd25dd7c9c23dd979faac0074cce299fff4a84d0e6eae1e4e",
    license="CC BY 4.0 (dataset card); contexts are Polish Wikipedia text, CC BY-SA",
    homepage="https://huggingface.co/datasets/clarin-pl/poquad",
)

EURLEXSUM = Upstream(
    name="EUR-Lex-Sum (Polish)",
    repo="dennlinger/eur-lex-sum",
    revision="33ecb2d630298e3f912d067aaaa71aaf4ee92404",
    path="data/polish/test.json",
    sha256="8baa386c77db1970a3c5f78d83306769120dc3469e3e3caf3465431f4b567f89",
    license=(
        "CC BY 4.0 (card metadata); the card text says CC BY-SA 4.0, "
        "so the sample is shared under CC BY-SA 4.0"
    ),
    homepage="https://huggingface.co/datasets/dennlinger/eur-lex-sum",
)

QA_SIZE = 50
SUMMARIZATION_SIZE = 20
QA_MAX_ANSWER_WORDS = 8
QA_MAX_CONTEXT_CHARS = 1500
SUMMARIZATION_MAX_WORDS = 6500


def _word_starts(*terms: str) -> re.Pattern:
    """Terms matched at the start of a word, case-insensitive."""
    return re.compile("|".join(rf"\b(?:{term})" for term in terms), re.IGNORECASE)


# Both samples are drawn from general-interest subjects, recognized by Polish word stems.
#
# A PoQuAD article qualifies when the definition that opens its lead ("Sahara – strefa
# pustynna ...") names one of these kinds of thing. The definition states what an article is
# about; words deeper in the text often belong to a side topic.
QA_SUBJECTS: dict[str, tuple[str, ...]] = {
    "geography": (
        "miast", "wieś", r"wsi\b", "gmin", "rzek", "jezior", "wysp", "szczyt", "pasm", "park",
        "państw", "stolic", "półwysep", "region", "krain", "dzielnic", "zatok", "wulkan",
        "pustyn",
    ),
    "nature": (
        "gatun", "podgatun", "roślin", "ptak", "ssak", "owad", "płaz", "drzew", "grzyb",
        "bylin", "krzew", r"ryb(a|y)\b", "dinozaur",
    ),
    "science": (
        "planet", "gwiazd", "galaktyk", "komet", "pierwiast", "teori", "zjawisk",
        "promieniowan", r"ciąg\b", "liczb", "twierdzeni", "algorytm", "jednostk",
    ),
    "technology": (
        "komputer", "oprogramowan", "smartfon", "telefon", "samoch", "samolot", "autobus",
        "protok", r"system\w* operacyjn", r"serwis\w* internet", "portal", "wyszukiwar",
        "konsol", "encyklopedi",
    ),
    "culture": (
        "powieś", "film", "serial", "album", "piosenk", "singel", r"utw[óo]r", r"oper[ay]\b",
        r"ari[ai]\b", "obraz", "rzeźb", "festiwal", "konkurs", "język", "alfabet", "muzeum",
        "teatr", "pomnik", r"gr[ay]\b", r"gier\b", "zespół muzyczn", r"program\w* telewizyjn",
        "czasopism", "komiks", "herb", "budyn", "pałac", r"zam(ek|ku)\b", "potraw", "napój",
        "owoc", "kostium", "strój",
    ),
    "sport": (
        "klub", "mistrzostw", "igrzysk", "turniej", "puchar", r"lig[ai]\b", "reprezentacj",
        "dyscyplin", "sport", "żużl", "olimpij", "mecz", "wyścig", "rozgryw",
    ),
    "history": (
        "histori", "dynasti", "starożytn", "średniowiecz", "epok", "cywilizacj",
        r"kultur\w* archeolog", "wykopalisk",
    ),
}  # fmt: skip

# An EUR-Lex act qualifies when the main clause of its summary title names one of these
# subjects, which follow the topic areas of the EUR-Lex summaries.
EURLEX_SUBJECTS: dict[str, tuple[str, ...]] = {
    "statistics": ("statyst", "spisów powszechnych", "demograf"),
    "education and training": ("eduk", "europass", "uczenia się"),
    "employment": ("pracownik", "pracowników", "miejsc pracy", "zatrudnieni"),
    "environment and climate": (
        "środowisk", "klimat", "emisji co2", "odpad", "hałas", "pestycyd",
    ),
    "agriculture, fisheries and food": (
        "rolnik", "rolnictw", r"ryb\b", "połow", "akwakultur", r"stad\w* (?:ryb|denn)",
        "dodatków", "żywności",
    ),
    "maritime affairs": ("morsk",),
    "regional policy": ("spójności", "rozwoju regionalnego"),
    "intellectual property": ("własności intelektualnej", "patent", "autorsk"),
    "civil justice": ("współpraca sądowa", "sądowych", "wiarygodności dokumentów"),
    "citizens and data protection": (
        "inicjatywa obywatelska", "ochrony danych", "przejrzystości",
    ),
    "trade and the single market": ("handlu", "homologacj"),
    "the EU budget": ("budżet",),
}  # fmt: skip

_QA_SUBJECT = _word_starts(*(term for terms in QA_SUBJECTS.values() for term in terms))
_EURLEX_SUBJECT = _word_starts(*(term for terms in EURLEX_SUBJECTS.values() for term in terms))
_DEFINITION_DASH = re.compile(r"\s[–\u2014-]\s")
_TITLE_BREAK = re.compile(r":|\s[–\u2014-]\s|\(")
DEFINITION_CHARS = 60


def article_definition(summary: str) -> str:
    """The head of the definition that opens a Wikipedia lead: the words after the dash."""
    m = _DEFINITION_DASH.search(summary[:300])
    start = m.end() if m else 0
    return summary[start : start + DEFINITION_CHARS]


def title_head(title: str) -> str:
    """The main clause of a summary title, before any colon, dash or bracket."""
    return _TITLE_BREAK.split(title, maxsplit=1)[0]


# Questions about people are left out (their answers are personal names), and so are yes/no
# questions, whose short "tak"/"nie" gold answers make span scores meaningless.
_PERSON_QUESTION = re.compile(
    r"^(kto|kogo|komu|kim|czyj\w*|z kim|o kim|przez kogo|czy)\b|"
    r"\b(badacz|naukow|odkryw|autor|trener|zawodni|piłkarz|aktor|piosenkar|wokalist|"
    r"mąż|męża|żon|protagonist|bohater|król|cesarz|prezes|zwycięzc|sylwetk|postać|postaci)",
    re.IGNORECASE,
)
# A given name followed by a typical Polish surname ("Jan Kowalski") means the item is about a
# person, which the privacy rule above keeps out.
_POLISH_FULL_NAME = re.compile(
    r"\b[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+ [A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]*"
    r"(ski|cki|dzki|ska|cka|dzka|wicz|czyk)\w*\b"
)

_BIOGRAPHY = re.compile(r"\(\s*ur\.|\bur\.\s|\bzm\.\s|\(\s*\d{1,2}\s+\w+\s+\d{3,4}\s*[–-]", re.I)


def download(up: Upstream, cache: Path) -> Path:
    """Download an upstream file once and check its SHA-256."""
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / up.local_name
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        req = urllib.request.Request(up.url, headers={"User-Agent": "polish-llm-bench/0.1"})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.rename(dest)
    actual = sha256_file(dest)
    if actual != up.sha256:
        raise ValueError(f"{up.name}: checksum {actual} does not match pinned {up.sha256}")
    return dest


def _id_rank(item_id: str) -> str:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()


def build_qa_sample(raw_path: Path, size: int = QA_SIZE) -> list[dict]:
    """Pick `size` answerable PoQuAD questions, one per article, in a fixed order."""
    data = json.loads(raw_path.read_text(encoding="utf-8"))["data"]
    candidates: list[tuple[str, dict]] = []
    for article in data:
        summary = article.get("summary") or ""
        if _BIOGRAPHY.search(summary[:400]):
            continue
        if not _QA_SUBJECT.search(article_definition(summary)):
            continue
        for p_idx, para in enumerate(article["paragraphs"]):
            context = para["context"]
            if len(context) > QA_MAX_CONTEXT_CHARS:
                continue
            for q_idx, qa in enumerate(para["qas"]):
                if qa.get("is_impossible") or not qa.get("answers"):
                    continue
                answer = qa["answers"][0]
                span = answer["text"].strip()
                question = qa["question"].strip()
                if not span or len(span.split()) > QA_MAX_ANSWER_WORDS or span not in context:
                    continue
                if len(question.split()) < 3 or _PERSON_QUESTION.search(question):
                    continue
                generative = (answer.get("generative_answer") or "").strip()
                if _POLISH_FULL_NAME.search(f"{question} {span} {generative}"):
                    continue
                if any(unicodedata.category(ch).startswith("S") for ch in span):
                    continue
                answers = [span]
                if generative and generative not in answers:
                    answers.append(generative)
                item_id = f"poquad-dev-{article['id']}-{p_idx}-{q_idx}"
                item = {
                    "id": item_id,
                    "title": article["title"],
                    "url": article.get("url", ""),
                    "context": context,
                    "question": question,
                    "answers": answers,
                }
                candidates.append((article["id"], item))
    candidates.sort(key=lambda pair: _id_rank(pair[1]["id"]))
    picked: list[dict] = []
    seen_articles: set = set()
    for article_id, item in candidates:
        if article_id in seen_articles:
            continue
        seen_articles.add(article_id)
        picked.append(item)
        if len(picked) == size:
            break
    if len(picked) < size:
        raise ValueError(f"only {len(picked)} QA items pass the filters")
    return picked


_SUMMARY_TAIL = re.compile(r"\n\s*(DOKUMENT GŁÓWNY|DOKUMENTY POWIĄZANE|GŁÓWNY DOKUMENT)\b.*", re.S)
_LAST_UPDATE = re.compile(r"\n[^\n]*ostatnia aktualizacja[^\n]*", re.I)


def clean_reference(summary: str) -> tuple[str, str]:
    """Return (title, cleaned reference summary) from an EUR-Lex summary page text."""
    lines = [ln.strip() for ln in summary.strip().splitlines()]
    title = lines[0] if lines else ""
    # The page repeats its title; drop leading copies of it and blank lines.
    while lines and (not lines[0] or lines[0] == title):
        lines.pop(0)
    text = "\n".join(lines)
    text = _SUMMARY_TAIL.sub("", "\n" + text).strip()
    text = _LAST_UPDATE.sub("", "\n" + text).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return title, text


def clean_document(reference: str) -> str:
    text = reference.replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def build_summarization_sample(raw_path: Path, size: int = SUMMARIZATION_SIZE) -> list[dict]:
    """Pick the `size` shortest EUR-Lex documents whose title names a general-interest subject."""
    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates = []
    for row in rows:
        words = len(row["reference"].split())
        if words > SUMMARIZATION_MAX_WORDS:
            continue
        title, reference = clean_reference(row["summary"])
        if not _EURLEX_SUBJECT.search(title_head(title)):
            continue
        candidates.append((words, row["celex_id"], title, reference, row["reference"]))
    candidates.sort(key=lambda c: (c[0], c[1]))
    picked = []
    for _words, celex, title, reference, document in candidates[:size]:
        picked.append(
            {
                "id": celex,
                "title": title,
                "document": clean_document(document),
                "reference": reference,
                "reference_words": len(reference.split()),
            }
        )
    if len(picked) < size:
        raise ValueError(f"only {len(picked)} summarization items pass the filters")
    return picked
