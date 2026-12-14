"""Prompt templates, in Polish. The same prompt goes to every model.

The heuristic baseline reads these prompts back (it sees only what a model sees), so the
section markers below are part of the contract between tasks and the baseline.
"""

from __future__ import annotations

DOC_START = "<<<"
DOC_END = ">>>"

QA_SYSTEM = (
    "Odpowiadasz po polsku na pytania do podanego tekstu. Podaj samą odpowiedź: najkrótszy "
    "fragment tekstu, który odpowiada na pytanie, bez pełnego zdania i bez wyjaśnień."
)
QA_USER = "Tekst:\n<<<\n{context}\n>>>\n\nPytanie: {question}\nOdpowiedź:"
QA_MARKER = "\nPytanie: "

SUMMARY_SYSTEM = (
    "Jesteś redaktorem streszczeń aktów prawnych Unii Europejskiej. "
    "Piszesz po polsku, rzeczowo i zwięźle."
)
SUMMARY_USER = (
    "Napisz po polsku streszczenie poniższego aktu prawnego UE w stylu serwisu „Streszczenia "
    "prawodawstwa UE”: najpierw cel aktu, potem najważniejsze postanowienia, na końcu od kiedy "
    "akt obowiązuje. Długość: około {words} słów. Nie dodawaj informacji spoza dokumentu."
    "\n\nDokument:\n<<<\n{document}\n>>>"
)
SUMMARY_MARKER = "Napisz po polsku streszczenie"

EXTRACTION_SYSTEM = (
    "Wyodrębniasz dane z polskich dokumentów. Odpowiadasz wyłącznie jednym obiektem JSON, "
    "bez komentarzy."
)
EXTRACTION_USER = (
    "Rodzaj dokumentu: {kind}.\n"
    "Wyodrębnij pola opisane w schemacie. Zasady:\n"
    "- daty w formacie RRRR-MM-DD, godziny w formacie GG:MM;\n"
    "- kwoty i liczby jako liczby JSON, bez waluty i spacji;\n"
    "- nazwy miast i dzielnic w mianowniku (np. „Kraków”, nie „w Krakowie”);\n"
    "- wartości wyliczeniowe dokładnie tak jak w schemacie;\n"
    "- jeśli informacji nie ma w dokumencie, wpisz null.\n\n"
    "Schemat:\n{schema}\n\n"
    "Dokument:\n<<<\n{document}\n>>>\n\n"
    "Odpowiedz obiektem JSON z dokładnie tymi polami."
)
EXTRACTION_MARKER = "Wyodrębnij pola opisane w schemacie"
SCHEMA_HEADER = "Schemat:\n"

TOOLS_SYSTEM = (
    "Jesteś asystentem głosowym. Jeśli prośba użytkownika pasuje do jednego z narzędzi, "
    "wywołaj dokładnie jedno narzędzie z poprawnymi argumentami. Jeśli żadne narzędzie nie "
    "pasuje albo brakuje informacji potrzebnych do wywołania, nie wywołuj narzędzia, tylko "
    "odpowiedz krótko tekstem. Daty podawaj jako RRRR-MM-DD, godziny jako GG:MM, nazwy miast "
    "w mianowniku. Nie dodawaj argumentów, o które użytkownik nie prosił. {today}"
)

# For servers without native tool calling (`tool_mode: prompt`).
PROMPT_TOOLS_HEADER = "Dostępne narzędzia (JSON Schema):"
PROMPT_TOOLS_INSTRUCTION = (
    "Odpowiedz wyłącznie jednym obiektem JSON: "
    '{"tool": "<nazwa narzędzia>", "arguments": {...}} albo, gdy żadne narzędzie nie pasuje, '
    '{"tool": null, "reply": "<krótka odpowiedź>"}.'
)


def schema_lines(fields: dict) -> str:
    """'- name (type: a | b): description' per field."""
    lines = []
    for name, spec in fields.items():
        kind = spec["type"]
        if kind == "enum":
            kind = "jedna z wartości: " + " | ".join(spec["values"])
        elif kind == "city":
            kind = "string"
        lines.append(f"- {name} ({kind}): {spec['description']}")
    return "\n".join(lines)
