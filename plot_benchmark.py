# /// script
# requires-python = ">=3.12"
# dependencies = ["plotly>=6.1.1,<8", "kaleido>=1,<2"]
# ///
"""Export the latest complete benchmark run as SVGs and an interactive page."""

import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
METRICS = (
    ("retrieval_qps", "Throughput", "Queries / second", ":,.0f"),
    ("batch_latency_p95_ms", "Tail latency", "p95 batch latency (ms)", ":.3f"),
)
INDEX_STYLES = {
    "flat": ("Flat", "#475569"),
    "ivf-flat": ("IVF-Flat", "#0072b2"),
    "ivf-pq": ("IVF-PQ", "#b64e00"),
    "ivf-rabitq-1bit": ("IVF-RaBitQ (1-bit)", "#008264"),
    "cagra": ("CAGRA", "#963b83"),
}
BACKEND_STYLES = {
    "classic": ("Classic GPU", "circle", "solid"),
    "cuvs": ("cuVS", "diamond", "dash"),
    "faiss-cpu": ("Faiss CPU", "triangle-up", "dot"),
}


def latest_complete_run(path):
    runs = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            runs[row["run_started_utc"]].append(row)

    def configuration(row):
        return tuple(row[key] for key in (
            "batch_size", "backend", "index", "nprobe", "itopk_size",
        ))

    # A change to the CAGRA iteration cap is part of a run's tuning.
    expected = {configuration(row) for rows in runs.values() for row in rows}
    for timestamp in sorted(runs, reverse=True):
        rows = runs[timestamp]
        configurations = {configuration(row) for row in rows}
        if configurations == expected and len(configurations) == len(rows):
            return timestamp, rows
    raise ValueError("No run covers every batch and search setting in benchmark.csv")


def figure_for_batch(batch, rows, recall_range, metric_ranges):
    figure = make_subplots(rows=1, cols=2, subplot_titles=[m[1] for m in METRICS])
    series = defaultdict(list)
    for row in rows:
        series[row["index"], row["backend"]].append(row)

    for (index, backend), points in sorted(series.items()):
        index_label, color = INDEX_STYLES[index]
        backend_label, symbol, dash = BACKEND_STYLES[backend]
        label = f"{index_label} · {backend_label}"
        points.sort(key=lambda row: float(row["recall_at_10"]))
        recall = [100 * float(row["recall_at_10"]) for row in points]
        settings = [
            f"nprobe = {row['nprobe']}" if row["nprobe"] else
            f"itopk = {row['itopk_size']}, max iterations = {row['max_iterations']}"
            if row["itopk_size"] else "Exact search"
            for row in points
        ]
        for col, (key, _, metric_label, fmt) in enumerate(METRICS, start=1):
            figure.add_trace(go.Scatter(
                x=recall,
                y=[float(row[key]) for row in points],
                name=label,
                legendgroup=label,
                showlegend=col == 1,
                mode="lines+markers" if len(points) > 1 else "markers",
                marker={"color": color, "symbol": symbol, "size": 9},
                line={"color": color, "dash": dash, "width": 2},
                customdata=settings,
                hovertemplate=(
                    "%{customdata}<br>Recall@10: %{x:.3f}%"
                    f"<br>{metric_label}: %{{y{fmt}}}<extra>{label}</extra>"
                ),
            ), row=1, col=col)

    figure.update_xaxes(title_text="Recall@10 (%)", range=recall_range, ticksuffix="%")
    for col, (key, _, label, _) in enumerate(METRICS, start=1):
        figure.update_yaxes(title_text=label, type="log", dtick=1,
                            range=metric_ranges[key], col=col)
    figure.update_layout(
        title={"text": f"Batch size {batch:,}", "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        height=500,
        margin={"l": 75, "r": 25, "t": 87, "b": 140},
        font={"family": "Arial, sans-serif", "size": 15, "color": "#1e293b"},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.31,
                "yanchor": "top", "entrywidth": 235},
    )
    return figure


def main():
    timestamp, rows = latest_complete_run(ROOT / "benchmark.csv")
    batches = defaultdict(list)
    for row in rows:
        batches[int(row["batch_size"])].append(row)
    series = {(row["index"], row["backend"]) for row in rows}
    assert all({(row["index"], row["backend"]) for row in batch} == series
               for batch in batches.values()), "An index is missing from a batch"

    recalls = [float(row["recall_at_10"]) for row in rows]
    if any(not 0 <= recall <= 1 for recall in recalls):
        raise ValueError("Recall@10 must be a fraction from 0 to 1")
    recall_range = [10 * math.floor(10 * min(recalls)), 101.5]
    metric_ranges = {}
    for key, *_ in METRICS:
        values = [float(row[key]) for row in rows]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"{key} must contain positive, finite values")
        metric_ranges[key] = [math.log10(min(values)) - 0.12, math.log10(max(values)) + 0.12]

    figures = {
        batch: figure_for_batch(batch, batches[batch], recall_range, metric_ranges)
        for batch in sorted(batches)
    }
    output = ROOT / "docs"
    output.mkdir(exist_ok=True)
    pio.write_images(
        list(figures.values()), [output / f"batch-{batch}.svg" for batch in figures],
        width=1040,
    )

    sections = []
    for position, (batch, figure) in enumerate(figures.items()):
        chart = figure.to_html(
            full_html=False, include_plotlyjs="cdn" if position == 0 else False,
            div_id=f"batch-{batch}-chart",
            config={"displaylogo": False, "responsive": True},
        )
        sections.append(
            f'<section id="batch-{batch}" aria-label="Batch size {batch:,}">'
            f'<div class="chart">{chart}</div></section>'
        )
    links = " · ".join(f'<a href="#batch-{batch}">{batch:,}</a>' for batch in figures)
    dataset = escape(rows[0]["dataset"])
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{dataset} vector search benchmarks</title>
<style>
body {{ margin: 0 auto; max-width: 1040px; padding: 24px 16px; color: #1e293b;
        font: 16px system-ui, sans-serif; }}
section {{ margin-block: 24px; overflow-x: auto; border: 1px solid #dbe2ea; }}
.chart {{ min-width: 850px; }}
</style>
</head>
<body>
<h1>{dataset} vector search benchmarks</h1>
<p>Run {escape(timestamp)}. Latency measures the time to return the whole batch.</p>
<p>Hover for measurements and search settings. Click a legend entry to toggle both plots.</p>
<nav aria-label="Batch sizes">Batch size {links}</nav>
{''.join(sections)}
</body>
</html>
""", encoding="utf-8")


if __name__ == "__main__":
    main()
