"""The bit-parallel LCS agrees with the textbook dynamic program."""

from __future__ import annotations

import random

from polish_llm_bench.metrics.text import lcs_length, word_tokens


def _lcs_dp(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def test_bit_parallel_lcs_matches_dynamic_programming():
    rng = random.Random(7)
    vocab = ["ala", "ma", "kota", "psa", "i", "łódź", "żółw"]
    for _ in range(300):
        a = [rng.choice(vocab) for _ in range(rng.randrange(0, 40))]
        b = [rng.choice(vocab) for _ in range(rng.randrange(0, 40))]
        assert lcs_length(a, b) == _lcs_dp(a, b)


def test_bit_parallel_lcs_on_summary_length_sequences():
    rng = random.Random(11)
    vocab = [f"w{i}" for i in range(60)]
    a = [rng.choice(vocab) for _ in range(700)]
    b = [rng.choice(vocab) for _ in range(650)]
    assert lcs_length(a, b) == _lcs_dp(a, b)


def test_word_tokens_keep_diacritics():
    assert word_tokens("Żółta ŁÓDŹ, 2026 r.") == ["żółta", "łódź", "2026", "r"]
