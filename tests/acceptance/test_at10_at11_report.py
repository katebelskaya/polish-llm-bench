"""AT-10 (report files, labels, n/a prices) and AT-11 (README and results agree, and reproduce)."""

from __future__ import annotations

import csv
import io

import pytest

from polish_llm_bench.report import (
    README_END,
    README_START,
    build_report,
    readme_block,
    write_report,
)


@pytest.fixture(scope="module")
def report(offline_run):
    out, _ = offline_run
    return build_report(out)


def test_at10_writes_markdown_csv_and_png(report, tmp_path):
    paths = write_report(report, tmp_path)
    assert {p.name for p in paths} == {"leaderboard.md", "leaderboard.csv", "leaderboard.png"}
    assert (tmp_path / "leaderboard.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    markdown = (tmp_path / "leaderboard.md").read_text(encoding="utf-8")
    assert "Pipeline run" in markdown


def test_at10_offline_rows_are_labeled(report):
    for row in report.rows:
        if row.provider == "heuristic":
            assert "(offline)" not in row.label
        else:
            assert row.label.endswith("(offline)")


def test_at10_missing_price_is_not_zero(report):
    rows = {row.model: row for row in report.rows}
    assert rows["llama-4-maverick"].cost_per_item is None
    assert rows["claude-opus-5-5"].cost_per_item > 0
    table = report.markdown()
    llama_line = next(line for line in table.splitlines() if "llama-4-maverick" in line)
    assert "n/a" in llama_line


def test_at10_csv_has_intervals(report):
    rows = list(csv.DictReader(io.StringIO(report.csv())))
    assert rows
    for column in ("qa_f1", "qa_f1_ci_low", "qa_f1_ci_high", "polish_score", "cost_per_item_usd"):
        assert column in rows[0]


def test_at11_readme_shows_the_committed_leaderboard(root):
    readme = (root / "README.md").read_text(encoding="utf-8")
    committed = (root / "results" / "leaderboard.md").read_text(encoding="utf-8").strip()
    start = readme.index(README_START) + len(README_START)
    block = readme[start : readme.index(README_END)].strip()
    assert block == readme_block(committed)


def test_at11_fresh_offline_run_reproduces_scores_and_costs(report, root):
    committed = list(csv.DictReader((root / "results" / "leaderboard.csv").open(encoding="utf-8")))
    fresh = list(csv.DictReader(io.StringIO(report.csv())))
    keep = [c for c in committed[0] if not c.startswith(("p50", "p95"))]
    assert [{c: r[c] for c in keep} for r in fresh] == [{c: r[c] for c in keep} for r in committed]
