"""`data/MANIFEST.json`: checksums, counts, sources and licenses of every data file."""

from __future__ import annotations

import json
from pathlib import Path

from polish_llm_bench.data import fetch, synth_extraction, synth_tools
from polish_llm_bench.data.io import sha256_file

TASK_FILES = {
    "qa": "qa/poquad_sample.jsonl",
    "summarization": "summarization/eurlexsum_pl_sample.jsonl",
    "extraction": "extraction/synthetic_docs.jsonl",
    "tool_calling": "tool_calling/requests.jsonl",
}
EXTRA_FILES = ("extraction/schemas.json", "tool_calling/tools.json")
EXPECTED_COUNTS = {"qa": 50, "summarization": 20, "extraction": 40, "tool_calling": 60}
MANIFEST = "MANIFEST.json"

_SYNTHETIC_LICENSE = "Apache-2.0 (generated in this repository; all names fictional)"


def _source(rel_path: str) -> dict:
    if rel_path.startswith("qa/"):
        up, selection = fetch.POQUAD, "SPEC.md §2.1"
    elif rel_path.startswith("summarization/"):
        up, selection = fetch.EURLEXSUM, "SPEC.md §2.2"
    else:
        module = synth_extraction if rel_path.startswith("extraction/") else synth_tools
        return {
            "source": "synthetic",
            "generator": module.__name__,
            "seed": module.SEED,
            "license": _SYNTHETIC_LICENSE,
        }
    return {
        "source": up.name,
        "homepage": up.homepage,
        "repo": up.repo,
        "revision": up.revision,
        "upstream_file": up.path,
        "upstream_sha256": up.sha256,
        "license": up.license,
        "selection": selection,
    }


def _count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def build_manifest(root: Path) -> dict:
    data = root / "data"
    files = {}
    for rel_path in (*TASK_FILES.values(), *EXTRA_FILES):
        path = data / rel_path
        entry = {"sha256": sha256_file(path)}
        if rel_path.endswith(".jsonl"):
            entry["items"] = _count(path)
        entry.update(_source(rel_path))
        files[rel_path] = entry
    return {"files": files}


def write_manifest(root: Path) -> Path:
    path = root / "data" / MANIFEST
    text = json.dumps(build_manifest(root), ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def verify(root: Path) -> list[str]:
    """Problems found in `data/` (an empty list means everything matches the manifest)."""
    data = root / "data"
    manifest_path = data / MANIFEST
    if not manifest_path.exists():
        return [f"missing {manifest_path}"]
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    problems = []
    expected_files = {*TASK_FILES.values(), *EXTRA_FILES}
    if set(recorded) != expected_files:
        problems.append(f"manifest lists {sorted(recorded)}, expected {sorted(expected_files)}")
    task_of = {path: task for task, path in TASK_FILES.items()}
    for rel_path in sorted(expected_files & set(recorded)):
        path = data / rel_path
        label = task_of.get(rel_path, rel_path)
        if not path.exists():
            problems.append(f"{label}: {rel_path} is missing")
            continue
        if sha256_file(path) != recorded[rel_path]["sha256"]:
            problems.append(f"{label}: {rel_path} does not match its SHA-256 in the manifest")
        if rel_path in task_of:
            count = _count(path)
            if count != EXPECTED_COUNTS[label] or count != recorded[rel_path].get("items"):
                problems.append(f"{label}: {count} items, expected {EXPECTED_COUNTS[label]}")
    return problems
