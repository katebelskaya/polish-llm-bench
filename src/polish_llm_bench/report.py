"""Leaderboard from a run: Markdown, CSV with bootstrap intervals, one chart, the README block."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from polish_llm_bench.metrics.stats import bootstrap_ci, mean, percentile
from polish_llm_bench.tasks import TASK_NAMES, get_task

README_START = "<!-- leaderboard:start -->"
README_END = "<!-- leaderboard:end -->"

# One entry per leaderboard column keeps the Markdown, the CSV and the chart in step.
COLUMNS = (
    ("qa", "em", "qa_em", "QA EM"),
    ("qa", "f1", "qa_f1", "QA F1"),
    ("summarization", "rouge_l", "sum_rouge_l", "Summ. ROUGE-L"),
    ("summarization", "chrf", "sum_chrf", "Summ. chrF"),
    ("extraction", "f1", "ext_f1", "Extraction F1"),
    ("tool_calling", "accuracy", "tool_acc", "Tool-call acc."),
)
PRIMARY = {
    "qa": "qa_f1",
    "summarization": "sum_rouge_l",
    "extraction": "ext_f1",
    "tool_calling": "tool_acc",
}
CHART_LABELS = {
    "qa_f1": "QA F1",
    "sum_rouge_l": "Summarization ROUGE-L",
    "ext_f1": "Extraction F1",
    "tool_acc": "Tool-call accuracy",
}
# A fixed order keeps each task's color stable across runs; the four colors passed a
# color-vision-deficiency check against the white background.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"

OFFLINE_NOTE = (
    "**Pipeline run.** Rows marked *(offline)* went through their provider adapters with no "
    "network calls and were answered by the heuristic baseline, with token counts estimated "
    "(characters / 4) at list prices and simulated latency. `make live` scores the models "
    "themselves."
)


@dataclass
class Row:
    model: str
    provider: str
    offline: bool
    items: int
    metrics: dict[str, float | None] = field(default_factory=dict)
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    polish_score: float | None = None
    cost_per_item: float | None = None
    p50: float | None = None
    p95: float | None = None
    errors: int = 0
    refusals: int = 0

    @property
    def label(self) -> str:
        return f"{self.model} (offline)" if self.offline else self.model


@dataclass
class Report:
    rows: list[Row]
    offline: bool
    tasks: list[str]
    item_counts: dict[str, int]

    def markdown(self) -> str:
        return render_markdown(self)

    def csv(self) -> str:
        return render_csv(self)


def _read_records(run_dir: Path) -> list[dict]:
    with (run_dir / "records.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_report(run_dir: Path) -> Report:
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = _read_records(run_dir)
    task_names = [t for t in TASK_NAMES if t in run["tasks"]]
    tasks = {name: get_task(name) for name in task_names}
    rows = []
    for model in run["models"]:
        mine = [r for r in records if r["model"] == model["name"]]
        if not mine:
            continue
        row = Row(
            model=model["name"],
            provider=model["provider"],
            offline=any(r["offline"] for r in mine),
            items=len(mine),
        )
        for task_name, task in tasks.items():
            scores = [r["scores"] for r in mine if r["task"] == task_name]
            if not scores:
                continue
            aggregated = task.aggregate(scores)
            for col_task, metric, column, _ in COLUMNS:
                if col_task == task_name:
                    row.metrics[column] = aggregated[metric]
            row.intervals[PRIMARY[task_name]] = bootstrap_ci(
                scores, lambda sample, task=task: task.aggregate(sample)[task.primary]
            )
        primaries = [row.metrics[PRIMARY[t]] for t in task_names if PRIMARY[t] in row.metrics]
        row.polish_score = mean(primaries)
        costs = [r["cost_usd"] for r in mine if r["cost_usd"] is not None]
        row.cost_per_item = mean(costs) if costs else None
        latencies = [r["latency_s"] for r in mine if r["latency_s"] is not None and not r["error"]]
        row.p50, row.p95 = percentile(latencies, 50), percentile(latencies, 95)
        row.errors = sum(1 for r in mine if r["error"])
        row.refusals = sum(1 for r in mine if r["stop_reason"] == "refusal")
        rows.append(row)
    # Offline rows tie with the baseline by construction; the real row goes above them.
    rows.sort(key=lambda r: (-(r.polish_score or 0.0), r.offline, r.label))
    counts = {t: len({r["item_id"] for r in records if r["task"] == t}) for t in task_names}
    return Report(rows=rows, offline=bool(run["offline"]), tasks=task_names, item_counts=counts)


def _score(value: float | None, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _cost(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    return f"${value:.4f}" if value >= 0.0001 else f"${value:.2e}"


def render_markdown(report: Report) -> str:
    headers = ["#", "Model", "Polish score"] + [h for _, _, c, h in COLUMNS if _shown(report, c)]
    headers += ["$ / item", "p50 s", "p95 s", "Errors"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + [":--"] + ["--:"] * (len(headers) - 2)) + "|",
    ]
    for rank, row in enumerate(report.rows, start=1):
        cells = [str(rank), row.label, _score(row.polish_score)]
        for _, _, column, _ in COLUMNS:
            if _shown(report, column):
                digits = 1 if column == "sum_chrf" else 3
                cells.append(_score(row.metrics.get(column), digits))
        cells += [_cost(row.cost_per_item), _score(row.p50, 2), _score(row.p95, 2), str(row.errors)]
        lines.append("| " + " | ".join(cells) + " |")
    counts = ", ".join(f"{t.replace('_', ' ')} {n}" for t, n in report.item_counts.items())
    parts = []
    if report.offline:
        parts.append(OFFLINE_NOTE)
    parts.append("\n".join(lines))
    parts.append(
        f"Items: {counts}. Polish score = mean of the four primary metrics (QA F1, "
        "summarization ROUGE-L, extraction F1, tool-call accuracy). chrF is on a 0-100 scale. "
        "95% bootstrap intervals are in `leaderboard.csv`."
    )
    return "\n\n".join(parts) + "\n"


def _shown(report: Report, column: str) -> bool:
    return any(column in row.metrics for row in report.rows)


def render_csv(report: Report) -> str:
    out = io.StringIO()
    columns = ["model", "label", "provider", "offline", "items", "polish_score"]
    for _, _, column, _ in COLUMNS:
        columns.append(column)
        if column in PRIMARY.values():
            columns += [f"{column}_ci_low", f"{column}_ci_high"]
    columns += ["cost_per_item_usd", "p50_latency_s", "p95_latency_s", "errors", "refusals"]
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()

    def fmt(value, digits=4):
        return "" if value is None else f"{value:.{digits}f}"

    for row in report.rows:
        line = {
            "model": row.model,
            "label": row.label,
            "provider": row.provider,
            "offline": str(row.offline).lower(),
            "items": row.items,
            "polish_score": fmt(row.polish_score),
            "cost_per_item_usd": fmt(row.cost_per_item, 8),
            "p50_latency_s": fmt(row.p50),
            "p95_latency_s": fmt(row.p95),
            "errors": row.errors,
            "refusals": row.refusals,
        }
        for _, _, column, _ in COLUMNS:
            line[column] = fmt(row.metrics.get(column))
            if column in row.intervals:
                low, high = row.intervals[column]
                line[f"{column}_ci_low"], line[f"{column}_ci_high"] = fmt(low), fmt(high)
        writer.writerow(line)
    return out.getvalue()


def render_chart(report: Report, path: Path) -> Path:
    """Grouped horizontal bars: the primary metric of each task, one group per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = [c for c in PRIMARY.values() if _shown(report, c)]
    rows = report.rows
    n = len(rows)
    dpi = 150
    height_in = 1.9 + 0.62 * n
    fig, ax = plt.subplots(figsize=(10, height_in), dpi=dpi)
    step = 0.8 / len(columns)
    group_px = (height_in - 1.9) * dpi / max(n, 1)
    # A 2 px gap separates neighbouring bars without drawing outlines.
    gap = 2 / max(group_px, 1)
    for k, column in enumerate(columns):
        values = [row.metrics.get(column) or 0.0 for row in rows]
        positions = [i - 0.4 + step * (k + 0.5) for i in range(n)]
        ax.barh(
            positions,
            values,
            height=step - gap,
            color=SERIES_COLORS[k],
            label=CHART_LABELS[column],
            zorder=3,
        )
    ax.set_yticks(range(n), [row.label for row in rows], color=TEXT_PRIMARY, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("score (0 to 1)", color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    title = "polish-llm-bench: primary metric per task"
    subtitle = (
        "pipeline run: every adapter answered by the heuristic baseline"
        if report.offline
        else "live run"
    )
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=TEXT_PRIMARY, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=9, color=TEXT_SECONDARY, pad=26)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(columns),
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.2,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return path


def write_report(report: Report, out_dir: Path, readme: Path | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = report.markdown()
    paths = [out_dir / "leaderboard.md", out_dir / "leaderboard.csv"]
    paths[0].write_text(markdown, encoding="utf-8")
    paths[1].write_text(report.csv(), encoding="utf-8")
    paths.append(render_chart(report, out_dir / "leaderboard.png"))
    if readme is not None:
        update_readme(Path(readme), markdown)
    return paths


_WORDS = "zero one two three four five six seven eight nine ten eleven twelve"


def readme_block(markdown: str) -> str:
    """The README block: a live leaderboard whole; a pipeline run shows the baseline row."""
    if not markdown.startswith("**Pipeline run.**"):
        return markdown.strip()
    lines = markdown.strip().splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("| # |"))
    rows = []
    for line in lines[head + 2 :]:
        if not line.startswith("|"):
            break
        rows.append(line)
    errors = sum(int(row.strip().strip("|").split("|")[-1]) for row in rows)
    words = _WORDS.split(" ")
    models = len(rows) - 1
    count = words[models] if models < len(words) else str(models)
    intro = (
        "Every adapter runs end to end: `make demo` sends all four tasks through the real "
        f"request-building and parsing code of each of the {count} model configurations, "
        f"offline, with {errors} errors, and `make live` turns the same run into the "
        "leaderboard on your accounts. The reference baseline (rules, regular expressions "
        "and a Polish gazetteer, no LLM) sets the bar a model has to clear:"
    )
    baseline = [row for row in rows if "| heuristic-baseline |" in row]
    notes = [line for line in lines if line.startswith("Items:")]
    return "\n".join([intro, "", lines[head], lines[head + 1], *baseline, "", *notes])


def update_readme(readme: Path, markdown: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ValueError(f"{readme} has no {README_START} ... {README_END} block")
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    readme.write_text(
        f"{head}{README_START}\n{readme_block(markdown)}\n{README_END}{tail}", "utf-8"
    )
