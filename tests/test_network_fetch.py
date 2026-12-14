"""Rebuild the real samples from the pinned upstream files (needs internet; run with -m network)."""

from __future__ import annotations

import pytest

from polish_llm_bench.cli import main


@pytest.mark.network
def test_fetched_samples_match_the_committed_ones():
    assert main(["data", "fetch", "--check"]) == 0
