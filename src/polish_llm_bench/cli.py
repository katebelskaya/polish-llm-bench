"""`plbench`: data checks, model list, benchmark runs and reports."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

from polish_llm_bench.config import load_models, missing_env, read_dotenv, select_models
from polish_llm_bench.paths import cache_dir, repo_root
from polish_llm_bench.tasks import TASK_NAMES


def _data_verify(_args) -> int:
    from polish_llm_bench.data import manifest

    problems = manifest.verify(repo_root())
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        return 1
    print(f"data OK: {', '.join(f'{t} {n}' for t, n in manifest.EXPECTED_COUNTS.items())}")
    return 0


def _compare_or_write(rendered: dict[str, bytes], write: bool) -> int:
    from polish_llm_bench.data import manifest

    data = repo_root() / "data"
    changed = [rel for rel, content in rendered.items() if
               not (data / rel).exists() or (data / rel).read_bytes() != content]  # fmt: skip
    if write:
        for rel, content in rendered.items():
            (data / rel).parent.mkdir(parents=True, exist_ok=True)
            (data / rel).write_bytes(content)
        path = manifest.write_manifest(repo_root())
        print(f"wrote {len(rendered)} file(s) and {path.relative_to(repo_root())}")
        return 0
    for rel in changed:
        print(f"DIFFERS {rel}")
    if changed:
        return 1
    print(f"identical: {', '.join(sorted(rendered))}")
    return 0


def _data_synth(args) -> int:
    from polish_llm_bench.data import synth

    return _compare_or_write(synth.render(), args.write)


def _data_fetch(args) -> int:
    from polish_llm_bench.data import fetch
    from polish_llm_bench.data.io import to_jsonl

    raw = cache_dir() / "raw"
    qa = fetch.build_qa_sample(fetch.download(fetch.POQUAD, raw))
    summaries = fetch.build_summarization_sample(fetch.download(fetch.EURLEXSUM, raw))
    rendered = {
        "qa/poquad_sample.jsonl": to_jsonl(qa),
        "summarization/eurlexsum_pl_sample.jsonl": to_jsonl(summaries),
    }
    return _compare_or_write(rendered, args.write)


def _environment(offline: bool, env_file: Path) -> dict[str, str]:
    if offline:
        return {}  # offline mode reads no keys
    from polish_llm_bench.config import live_environment

    return live_environment(env_file)


def _models(args) -> int:
    env = {**read_dotenv(args.env_file), **os.environ}
    print(f"{'model':<26} {'provider':<18} {'model id':<44} live mode needs")
    for spec in load_models():
        needs = missing_env(spec, env)
        status = "ready" if not needs else ", ".join(needs)
        print(f"{spec.name:<26} {spec.provider:<18} {spec.model!s:<44} {status}")
    return 0


def _run(args) -> int:
    from polish_llm_bench.runner import MissingCredentials, run_benchmark

    models = select_models(load_models(), args.models)
    tasks = TASK_NAMES if args.tasks in (None, "all") else tuple(args.tasks.split(","))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or f"runs/{'offline' if args.offline else 'live'}-{stamp}")
    try:
        result = run_benchmark(
            models=models,
            task_names=tasks,
            out_dir=out,
            offline=args.offline,
            env=_environment(args.offline, args.env_file),
            concurrency=args.concurrency,
            limit=args.limit,
            progress=print,
        )
    except MissingCredentials as exc:
        print(exc, file=sys.stderr)
        return 2
    print(
        f"{result.records_written} new records, {result.skipped} already done, "
        f"{len(result.errors)} errors -> {out}/records.jsonl"
    )
    for error in result.errors[:20]:
        print(f"  error: {error}")
    print(f"next: plbench report {out}")
    return 1 if any("fatal" in e for e in result.errors) else 0


def _report(args) -> int:
    from polish_llm_bench.report import build_report, write_report

    report = build_report(Path(args.run_dir))
    out = Path(args.out or args.run_dir)
    paths = write_report(report, out, readme=Path(args.readme) if args.readme else None)
    for path in paths:
        print(f"wrote {path}")
    if args.readme:
        print(f"updated the leaderboard block in {args.readme}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plbench", description="Benchmark LLMs on Polish-language tasks."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="check, regenerate or fetch the benchmark data")
    data_sub = data.add_subparsers(dest="action", required=True)
    data_sub.add_parser("verify", help="checksums and counts against data/MANIFEST.json")
    for name, helptext in (
        ("synth", "regenerate the synthetic sets (compare, or --write)"),
        ("fetch", "rebuild the real samples from pinned upstream files (network)"),
    ):
        p = data_sub.add_parser(name, help=helptext)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--check", action="store_true", help="compare with data/ (default)")
        mode.add_argument("--write", action="store_true", help="overwrite data/ and the manifest")

    models = sub.add_parser("models", help="configured models and what live mode needs")
    models.add_argument("--env-file", type=Path, default=repo_root() / ".env")

    run = sub.add_parser("run", help="run models on tasks")
    run.add_argument("--offline", action="store_true", help="offline clients, no keys")
    run.add_argument("--models", default="all", help="comma-separated names or 'all'")
    run.add_argument("--tasks", default="all", help=f"comma-separated: {','.join(TASK_NAMES)}")
    run.add_argument("--limit", type=int, default=None, help="items per task (smoke tests)")
    run.add_argument("--out", default=None, help="run directory (resumes if it exists)")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--env-file", type=Path, default=repo_root() / ".env")

    report = sub.add_parser("report", help="leaderboard Markdown, CSV and chart for a run")
    report.add_argument("run_dir")
    report.add_argument("--out", default=None, help="output directory (default: the run dir)")
    report.add_argument("--readme", default=None, help="also update this README's block")
    return parser


HANDLERS = {
    ("data", "verify"): _data_verify,
    ("data", "synth"): _data_synth,
    ("data", "fetch"): _data_fetch,
    ("models", None): _models,
    ("run", None): _run,
    ("report", None): _report,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return HANDLERS[(args.command, getattr(args, "action", None))](args)


if __name__ == "__main__":
    raise SystemExit(main())
