"""Run models on tasks: one record per model and item, resumable, with retries."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from polish_llm_bench import __version__, providers
from polish_llm_bench.config import ModelSpec, missing_env, resolve_model
from polish_llm_bench.data.io import dumps_line, sha256_file
from polish_llm_bench.data.manifest import TASK_FILES
from polish_llm_bench.paths import repo_root
from polish_llm_bench.pricing import Pricing, load_pricing
from polish_llm_bench.providers.base import (
    ChatRequest,
    ChatResponse,
    FatalError,
    RequestError,
    RetryableError,
)
from polish_llm_bench.tasks import Task, get_task

MAX_ATTEMPTS = 4
BACKOFF_BASE_S = 2.0
TEXT_LIMIT = 4000


class MissingCredentials(RuntimeError):
    """Live mode was asked for models whose credentials are not configured."""


@dataclass
class RunResult:
    out_dir: Path
    requests_made: int = 0
    records_written: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)


def prompt_hash(spec: ModelSpec, request: ChatRequest) -> str:
    """Identifies a request: same model settings and same prompt give the same hash."""
    payload = {
        "provider": spec.provider,
        "model": spec.model,
        "params": spec.params,
        "tool_mode": spec.tool_mode,
        "max_output_tokens": spec.max_output_tokens or request.max_output_tokens,
        "system": request.system,
        "user": request.user,
        "tools": [asdict(t) for t in request.tools or ()],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _load_done(path: Path) -> set[tuple[str, str, str, str]]:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["model"], r["task"], r["item_id"], r["prompt_hash"]))
    return done


def _call_with_retries(provider, request: ChatRequest, sleep: Callable[[float], None]):
    """(response, latency of the successful attempt, attempts, error message or None)."""
    clock = getattr(provider, "clock", time.perf_counter)
    error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = clock()
        try:
            response = provider.complete(request)
            return response, clock() - started, attempt, None
        except RetryableError as exc:
            error = str(exc)
            if attempt < MAX_ATTEMPTS:
                sleep(BACKOFF_BASE_S * 2 ** (attempt - 1) * (1 + random.random()))
        except FatalError:
            raise
        except RequestError as exc:
            return None, None, attempt, str(exc)
    return None, None, MAX_ATTEMPTS, error


def _record(
    spec: ModelSpec,
    provider,
    task: Task,
    item: dict,
    key: str,
    response: ChatResponse | None,
    latency: float | None,
    attempts: int,
    error: str | None,
    pricing: Pricing,
    run_date: dt.date,
    offline: bool,
) -> dict[str, Any]:
    if response is not None:
        prediction = task.parse(item, response)
        cost = pricing.cost(spec.pricing, response.input_tokens, response.output_tokens, run_date)
    else:
        prediction, cost = task.empty_prediction(item), None
    return {
        "model": spec.name,
        "provider": spec.provider,
        "model_id": getattr(provider, "model", spec.model),
        "task": task.name,
        "item_id": item["id"],
        "prompt_hash": key,
        "offline": bool(offline and spec.provider != "heuristic"),
        "prediction": prediction,
        "text": (response.text if response else "")[:TEXT_LIMIT],
        "scores": task.score(item, prediction),
        "input_tokens": response.input_tokens if response else None,
        "output_tokens": response.output_tokens if response else None,
        "cost_usd": round(cost, 8) if cost is not None else None,
        "latency_s": round(latency, 4) if latency is not None else None,
        "attempts": attempts,
        "error": error,
        "stop_reason": response.stop_reason if response else None,
    }


def _data_checksums(root: Path) -> dict[str, str]:
    return {task: sha256_file(root / "data" / rel) for task, rel in TASK_FILES.items()}


def run_benchmark(
    models: Iterable[ModelSpec],
    task_names: Iterable[str],
    out_dir: Path,
    offline: bool,
    env: Mapping[str, str] | None = None,
    concurrency: int = 4,
    limit: int | None = None,
    pricing: Pricing | None = None,
    run_date: dt.date | None = None,
    progress: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunResult:
    models = list(models)
    task_names = list(task_names)
    env = dict(os.environ) if env is None else dict(env)
    if not offline:
        missing = {m.name: missing_env(m, env) for m in models}
        missing = {name: needs for name, needs in missing.items() if needs}
        if missing:
            lines = [f"  {name}: {', '.join(needs)}" for name, needs in missing.items()]
            raise MissingCredentials(
                "Live mode needs these settings (put them in .env, see .env.example):\n"
                + "\n".join(lines)
            )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pricing = pricing or load_pricing()
    run_date = run_date or dt.date.today()
    tasks = [get_task(name) for name in task_names]
    records_path = out_dir / "records.jsonl"
    done = _load_done(records_path)
    result = RunResult(out_dir=out_dir)
    run_info = {
        "version": __version__,
        "offline": offline,
        "run_date": run_date.isoformat(),
        "tasks": task_names,
        "limit": limit,
        "models": [
            {**asdict(m), "resolved_model": resolve_model(m, env) if not offline else m.model}
            for m in models
        ],
        "data_sha256": _data_checksums(repo_root()),
    }
    (out_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    lock = threading.Lock()

    for spec in models:
        provider = providers.build_provider(spec, offline=offline, env=env)
        jobs = []
        for task in tasks:
            items = task.items()[:limit] if limit else task.items()
            for item in items:
                request = task.build_request(item)
                key = prompt_hash(spec, request)
                if (spec.name, task.name, item["id"], key) in done:
                    result.skipped += 1
                    continue
                jobs.append((task, item, request, key))
        fatal: list[str] = []

        def work(job, spec=spec, provider=provider, fatal=fatal):
            if fatal:
                return None
            task, item, request, key = job
            try:
                response, latency, attempts, error = _call_with_retries(provider, request, sleep)
            except FatalError as exc:
                fatal.append(str(exc))
                return None
            return _record(
                spec, provider, task, item, key, response, latency, attempts, error,
                pricing, run_date, offline,
            )  # fmt: skip

        with (
            ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
            records_path.open("a", encoding="utf-8") as out,
        ):
            for record in pool.map(work, jobs):
                if record is None:
                    continue
                with lock:
                    out.write(dumps_line(record) + "\n")
                result.requests_made += record["attempts"]
                result.records_written += 1
                if record["error"]:
                    result.errors.append(f"{spec.name} {record['task']} {record['item_id']}: "
                                         f"{record['error']}")  # fmt: skip
        if fatal:
            result.errors.append(f"{spec.name}: stopped after a fatal error: {fatal[0]}")
        if progress:
            label = (
                f"{spec.name} (offline)" if offline and spec.provider != "heuristic" else spec.name
            )
            progress(f"{label}: {len(jobs)} requests, {len(fatal)} fatal errors")
    return result
