"""Where the repository's data, configs and outputs live."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """The checkout root: `PLBENCH_ROOT` if set, else three levels above this file."""
    override = os.environ.get("PLBENCH_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return repo_root() / "data"


def configs_dir() -> Path:
    return repo_root() / "configs"


def cache_dir() -> Path:
    return repo_root() / ".cache"
