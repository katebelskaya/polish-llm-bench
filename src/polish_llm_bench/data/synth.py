"""Render both synthetic sets to the exact bytes committed under `data/`."""

from __future__ import annotations

import json

from polish_llm_bench.data import synth_extraction, synth_tools
from polish_llm_bench.data.io import to_jsonl

SEED = 2026


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def render(seed: int = SEED) -> dict[str, bytes]:
    """Relative path under `data/` -> file content."""
    return {
        "extraction/synthetic_docs.jsonl": to_jsonl(synth_extraction.generate(seed)),
        "extraction/schemas.json": _json_bytes(synth_extraction.SCHEMAS),
        "tool_calling/requests.jsonl": to_jsonl(synth_tools.generate(seed)),
        "tool_calling/tools.json": _json_bytes(synth_tools.TOOLS),
    }
