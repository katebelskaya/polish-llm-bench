"""AT-2: the synthetic generators are deterministic and match the committed files."""

from __future__ import annotations

from polish_llm_bench.data import synth


def test_at2_regenerating_gives_identical_bytes(root):
    rendered = synth.render()
    assert set(rendered) == {
        "extraction/synthetic_docs.jsonl",
        "extraction/schemas.json",
        "tool_calling/requests.jsonl",
        "tool_calling/tools.json",
    }
    for rel_path, content in rendered.items():
        committed = (root / "data" / rel_path).read_bytes()
        assert committed == content, f"{rel_path} differs from a fresh generation"


def test_at2_two_renders_are_equal():
    assert synth.render() == synth.render()


def test_at2_seed_changes_output():
    assert synth.render(seed=1) != synth.render()
