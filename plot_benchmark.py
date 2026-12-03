# /// script
# requires-python = ">=3.12"
# dependencies = ["plotly>=6.1.1,<8", "kaleido>=1,<2"]
# ///
"""Export the latest complete benchmark run as SVGs and an interactive page."""

import csv
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder


ROOT = Path(__file__).resolve().parent
RECALL_TARGET = 0.995
RECALL_BAND = (0.994, 0.996)
RABITQ = "ivf-rabitq-1bit"
METRICS = (
    ("retrieval_qps", "Throughput", "Queries / second", ":,.0f"),
    ("batch_latency_p95_ms", "Tail latency", "p95 batch latency (ms)", ":.3f"),
)
INDEX_STYLES = {
    "flat": ("Flat", "#475569"),
    "ivf-flat": ("IVF-Flat", "#0072b2"),
    "ivf-pq": ("IVF-PQ", "#b64e00"),
    RABITQ: ("IVF-RaBitQ (1-bit)", "#008264"),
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

    def coverage(rows):
        return {(row["batch_size"], row["backend"], row["index"]) for row in rows}

    expected = set().union(*(coverage(rows) for rows in runs.values()))
    batch_sizes = {batch for batch, _, _ in expected}
    for timestamp in sorted(runs, reverse=True):
        rows = runs[timestamp]
        sweeps = defaultdict(set)
        for row in rows:
            setting = (row["backend"], row["index"], row["nprobe"], row["itopk_size"])
            sweeps[setting].add(row["batch_size"])
        if (coverage(rows) == expected
                and all(sizes == batch_sizes for sizes in sweeps.values())
                and sum(map(len, sweeps.values())) == len(rows)):
            return timestamp, rows
    raise ValueError("No run covers every batch and index with complete sweeps in benchmark.csv")


def figure_for_batch(batch, rows, recall_range, metric_ranges, *, stacked=False):
    figure = make_subplots(
        rows=2 if stacked else 1, cols=1 if stacked else 2,
        subplot_titles=[metric[1] for metric in METRICS], vertical_spacing=0.21,
    )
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
        for position, (key, _, metric_label, fmt) in enumerate(METRICS, start=1):
            figure.add_trace(go.Scatter(
                x=recall,
                y=[float(row[key]) for row in points],
                name=label,
                legendgroup=label,
                meta=index,
                showlegend=position == 1,
                mode="lines+markers" if len(points) > 1 else "markers",
                marker={"color": color, "symbol": symbol, "size": 9},
                line={"color": color, "dash": dash, "width": 2},
                customdata=settings,
                hovertemplate=(
                    "%{customdata}<br>Recall@10: %{x:.3f}%"
                    f"<br>{metric_label}: %{{y{fmt}}}<extra>{label}</extra>"
                ),
            ), row=position if stacked else 1, col=1 if stacked else position)

    figure.update_xaxes(title_text="Recall@10 (%)", range=recall_range, ticksuffix="%")
    for position, (key, _, label, _) in enumerate(METRICS, start=1):
        figure.update_yaxes(
            title_text=label, type="log", dtick=1, range=metric_ranges[key],
            row=position if stacked else 1, col=1 if stacked else position,
        )
    figure.update_layout(
        title={"text": f"Batch size {batch:,}", "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        height=820 if stacked else 500,
        margin={"l": 65 if stacked else 75, "r": 20 if stacked else 25,
                "t": 87, "b": 245 if stacked else 140},
        font={"family": "Arial, sans-serif", "size": 13 if stacked else 15,
              "color": "#1e293b"},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center",
                "y": -0.125 if stacked else -0.31, "yanchor": "top",
                "entrywidth": 245 if stacked else 235},
    )
    return figure


def matched_rows(batches):
    matched = {}
    for index, backend in (("ivf-flat", "cuvs"), ("ivf-flat", "classic"), ("cagra", "cuvs")):
        matched[index, backend] = [
            min(
                (row for row in rows if (row["index"], row["backend"]) == (index, backend)
                 and RECALL_BAND[0] <= float(row["recall_at_10"]) <= RECALL_BAND[1]),
                key=lambda row: abs(float(row["recall_at_10"]) - RECALL_TARGET),
                default=None,
            )
            for _, rows in sorted(batches.items())
        ]
    return matched


def summary_figure(batches, matched, key, metric_label, fmt):
    baseline = matched["ivf-flat", "cuvs"]
    figure = go.Figure()
    for (index, backend), points in matched.items():
        index_label, color = INDEX_STYLES[index]
        backend_label, symbol, dash = BACKEND_STYLES[backend]
        ratios = [float(row[key]) / float(reference[key]) if row and reference else None
                  for row, reference in zip(points, baseline, strict=True)]
        labels = [f"{ratio:.2f}×" if ratio is not None and position in (0, len(points) - 1) else ""
                  for position, ratio in enumerate(ratios)]
        if points is baseline:
            color, labels = "#64748b", None
        figure.add_scatter(
            x=[f"{batch:,}" for batch in batches], y=ratios,
            name=f"{index_label} · {backend_label}",
            mode="lines+markers+text" if labels else "lines+markers",
            line={"color": color, "dash": dash, "width": 3 if index == "cagra" else 2},
            marker={"symbol": symbol, "size": 8}, text=labels, textposition="top center",
            customdata=[(float(row[key]), 100 * float(row["recall_at_10"])) if row else None
                        for row in points],
            hovertemplate=(
                "Batch %{x}<br>Relative to cuVS IVF-Flat: %{y:.2f}×"
                f"<br>{metric_label}: %{{customdata[0]{fmt}}}"
                "<br>Recall@10: %{customdata[1]:.3f}%"
            ),
        )
    figure.update_xaxes(type="category", title_text="Batch size",
                        categoryarray=[f"{batch:,}" for batch in batches])
    largest_ratio = max((ratio for trace in figure.data for ratio in trace.y
                         if ratio is not None), default=1)
    figure.update_yaxes(ticksuffix="×", rangemode="tozero",
                        range=[0, largest_ratio * 1.2])
    if all(row is None for row in baseline):
        figure.add_annotation(text="No cuVS IVF-Flat points in the recall band",
                              x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    figure.update_layout(
        template="plotly_white", height=325,
        margin={"l": 45, "r": 22, "t": 20, "b": 92},
        legend={"orientation": "h", "y": -0.31, "yanchor": "top"},
    )
    return figure


def write_page(path, timestamp, dataset, batches, figures, recall_range, metric_ranges):
    matched = matched_rows(batches)
    batch_sizes = sorted(batches)
    config = {"displaylogo": False, "responsive": True}
    summary = []
    for position, (key, title, label, fmt) in enumerate(METRICS):
        chart = summary_figure(batch_sizes, matched, key, label, fmt).to_html(
            full_html=False, include_plotlyjs="cdn" if position == 0 else False,
            div_id=f"summary-{position}", config=config,
        )
        summary.append(f"<div><h3>Relative {title.lower()}</h3>{chart}</div>")

    baseline = matched["ivf-flat", "cuvs"]
    cagra = matched["cagra", "cuvs"]
    lead = ""
    for batch, graph, reference in reversed(list(zip(batch_sizes, cagra, baseline, strict=True))):
        if graph is None or reference is None:
            continue
        qps_ratio = float(graph["retrieval_qps"]) / float(reference["retrieval_qps"])
        p95_ratio = float(graph["batch_latency_p95_ms"]) / float(reference["batch_latency_p95_ms"])
        latency_direction = "lower" if p95_ratio < 1 else "higher"
        lead = (
            f'<p class="lead">At batch {batch:,}, cuVS CAGRA delivered '
            f"<strong>{qps_ratio:.2f}× the throughput</strong> of cuVS IVF-Flat with "
            f"<strong>{abs(1 - p95_ratio):.0%} {latency_direction} p95 batch latency</strong>.</p>"
        )
        break
    largest = max(figures)
    options = "".join(
        f'<option value="{batch}"{" selected" if batch == largest else ""}>{batch:,}</option>'
        for batch in figures
    )
    details = ",".join(f'"{batch}":{figure.to_json()}' for batch, figure in figures.items())
    details = details.replace("<", "\\u003c")
    mobile = figure_for_batch(
        largest, batches[largest], recall_range, metric_ranges, stacked=True,
    )
    mobile_layout = json.dumps(
        mobile.layout, cls=PlotlyJSONEncoder, separators=(",", ":"),
    ).replace("<", "\\u003c")
    without_rabitq = [
        log_range([float(row[key]) for rows in batches.values() for row in rows
                   if row["index"] != RABITQ])
        for key, *_ in METRICS
    ]

    path.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(dataset)} vector search benchmarks</title>
<style>
body {{ margin: 0 auto; max-width: 1040px; padding: 24px 16px; color: #1e293b;
        font: 16px/1.5 system-ui, sans-serif; }}
h1, h2, h3 {{ line-height: 1.2; }}
h1 {{ margin-bottom: 12px; }}
section {{ margin-block: 28px; }}
.lead {{ background: #f6edf6; border-left: 4px solid #963b83; padding: 12px 16px; }}
.summary {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.summary > div, #detail-chart {{ min-width: 0; border: 1px solid #dbe2ea; }}
.summary h3 {{ margin: 16px 16px 0; }}
#controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px 24px; margin-block: 16px; }}
select {{ font: inherit; margin-left: 6px; }}
footer {{ overflow-wrap: anywhere; }}
@media (max-width: 760px) {{ .summary {{ grid-template-columns: minmax(0, 1fr); }} }}
</style>
</head>
<body>
<h1>{escape(dataset)} vector search benchmarks</h1>
<section aria-labelledby="matched-title">
<h2 id="matched-title">Performance at ~99.5% Recall@10</h2>
{lead}
<p>For each index and batch size, the plots use the measured point closest to 99.5% within
99.4–99.6% Recall@10. cuVS IVF-Flat is the 1× baseline. Gaps indicate that an index or its
baseline has no point in the band. Higher throughput and lower latency are better.</p>
<div class="summary">{"".join(summary)}</div>
</section>
<section aria-labelledby="detail-title">
<h2 id="detail-title">Full recall sweeps</h2>
<p>Hover for measurements and settings. Click a legend entry to toggle that index in both plots.</p>
<div id="controls">
<label>Batch size <select id="batch-size">{options}</select></label>
<label><input type="checkbox" id="recall-zoom"> Zoom to 99–100% recall</label>
<label><input type="checkbox" id="show-rabitq" checked> Show RaBitQ</label>
</div>
<div id="detail-chart"></div>
</section>
<footer><p>Run {escape(timestamp)}. Batch latency measures the time to return the whole batch.</p></footer>
<script type="application/json" id="detail-data">{{{details}}}</script>
<script type="application/json" id="mobile-layout">{mobile_layout}</script>
<script>
const batchSize = document.getElementById("batch-size");
const recallZoom = document.getElementById("recall-zoom");
const showRabitq = document.getElementById("show-rabitq");
const detailChart = document.getElementById("detail-chart");
const mobile = matchMedia("(max-width: 760px)");
const figures = JSON.parse(document.getElementById("detail-data").textContent);
const mobileLayout = JSON.parse(document.getElementById("mobile-layout").textContent);
const rangesWithoutRabitq = {json.dumps(without_rabitq)};
const isRabitq = trace => trace.meta === {json.dumps(RABITQ)};

function recallRange() {{
    return recallZoom.checked ? [99, 100] : figures[batchSize.value].layout.xaxis.range;
}}

function performanceRanges() {{
    const {{yaxis, yaxis2}} = figures[batchSize.value].layout;
    return showRabitq.checked ? [yaxis.range, yaxis2.range] : rangesWithoutRabitq;
}}

function renderDetails() {{
    const figure = figures[batchSize.value];
    const layout = structuredClone(mobile.matches ? mobileLayout : figure.layout);
    layout.title = figure.layout.title;
    for (const axis of ["xaxis", "xaxis2"]) layout[axis].range = recallRange();
    [layout.yaxis.range, layout.yaxis2.range] = performanceRanges();
    const traces = structuredClone(figure.data);
    for (const trace of traces.filter(isRabitq)) trace.visible = showRabitq.checked;
    Plotly.react(detailChart, traces, layout, {{displaylogo: false, responsive: true}});
}}

batchSize.addEventListener("change", renderDetails);
mobile.addEventListener("change", renderDetails);
recallZoom.addEventListener("change", () => Plotly.relayout(detailChart, {{
    "xaxis.range": recallRange(), "xaxis2.range": recallRange()
}}));
showRabitq.addEventListener("change", () => {{
    const indices = detailChart.data.flatMap((trace, index) => isRabitq(trace) ? [index] : []);
    if (!indices.length) return;
    const [throughputRange, latencyRange] = performanceRanges();
    Plotly.update(detailChart, {{visible: showRabitq.checked}}, {{
        "yaxis.range": throughputRange, "yaxis.autorange": false,
        "yaxis2.range": latencyRange, "yaxis2.autorange": false
    }}, indices);
}});
renderDetails();
</script>
</body>
</html>
""", encoding="utf-8")


def log_range(values):
    return [math.log10(min(values)) - 0.12, math.log10(max(values)) + 0.12]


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
        metric_ranges[key] = log_range(values)

    figures = {
        batch: figure_for_batch(batch, batches[batch], recall_range, metric_ranges)
        for batch in sorted(batches)
    }
    output = ROOT / "docs" / "plots"
    output.mkdir(parents=True, exist_ok=True)
    pio.write_images(
        list(figures.values()), [output / f"batch-{batch}.svg" for batch in figures],
        width=1040,
    )

    write_page(output / "index.html", timestamp, rows[0]["dataset"],
               batches, figures, recall_range, metric_ranges)


if __name__ == "__main__":
    main()
