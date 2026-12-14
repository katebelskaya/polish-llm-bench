"""Shared fixtures. Tests never reach the internet: an autouse guard allows loopback only."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from polish_llm_bench.config import load_models
from polish_llm_bench.paths import repo_root
from polish_llm_bench.runner import run_benchmark
from polish_llm_bench.tasks import TASK_NAMES

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch, request):
    if request.node.get_closest_marker("network"):
        return
    real_connect = socket.socket.connect

    def guarded(self, address):
        if isinstance(address, tuple) and address[0] not in LOOPBACK:
            raise RuntimeError(f"network access attempted in an offline test: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture(scope="session")
def root() -> Path:
    return repo_root()


@pytest.fixture(scope="session")
def offline_run(tmp_path_factory):
    """One full offline run of every configured model on every task, shared by the run tests."""
    out = tmp_path_factory.mktemp("offline-run")
    result = run_benchmark(
        models=load_models(),
        task_names=TASK_NAMES,
        out_dir=out,
        offline=True,
        env={},
        concurrency=4,
    )
    return out, result
