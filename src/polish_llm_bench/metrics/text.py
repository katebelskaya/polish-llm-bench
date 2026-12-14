"""Text metrics that keep Polish letters intact: EM, token F1, ROUGE-L and chrF."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from sacrebleu.metrics import CHRF

_WORD = re.compile(r"\w+", re.UNICODE)
_CHRF = CHRF()


def normalize(text: str) -> str:
    """NFKC, case fold, punctuation to spaces, collapsed whitespace. Diacritics stay."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


def exact_match(prediction: str, golds: list[str]) -> float:
    pred = normalize(prediction)
    return float(any(pred == normalize(g) for g in golds))


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, golds: list[str]) -> float:
    """SQuAD token F1, the maximum over the gold answers."""
    pred = _tokens(prediction)
    if not pred:
        return 0.0
    return max(_f1(pred, _tokens(g)) for g in golds)


def word_tokens(text: str) -> list[str]:
    """Lowercased Unicode word tokens, the unit of ROUGE-L here."""
    return _WORD.findall((text or "").casefold())


def lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence, bit-parallel (Allison-Dix / Hyyrö).

    One integer holds a bit per position of `a`; each token of `b` updates it with a few
    big-integer operations, so long summaries score in milliseconds.
    """
    if not a or not b:
        return 0
    masks: dict[str, int] = {}
    for i, token in enumerate(a):
        masks[token] = masks.get(token, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for token in b:
        u = v & masks.get(token, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - v.bit_count()


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 (beta = 1) over word tokens."""
    pred, ref = word_tokens(prediction), word_tokens(reference)
    lcs = lcs_length(pred, ref)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


def chrf(prediction: str, reference: str) -> float:
    """sacreBLEU chrF (character 6-grams, beta = 2), 0 to 100."""
    if not (prediction or "").strip():
        return 0.0
    return _CHRF.sentence_score(prediction, [reference]).score
