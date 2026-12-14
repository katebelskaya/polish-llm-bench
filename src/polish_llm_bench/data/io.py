"""Deterministic JSONL reading and writing, and file checksums."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def dumps_line(obj: Any) -> str:
    """One JSONL line: UTF-8 text kept as is, keys in insertion order, compact separators."""
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def to_jsonl(items: Iterable[dict]) -> bytes:
    return "".join(dumps_line(item) + "\n" for item in items).encode("utf-8")


def write_jsonl(path: Path, items: Iterable[dict]) -> bytes:
    data = to_jsonl(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
