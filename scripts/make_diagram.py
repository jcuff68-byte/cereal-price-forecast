"""Draws the pipeline diagram used in the README, report and slides.

    python scripts/make_diagram.py      # writes docs/pipeline_diagram.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, LINE = "#191919", "#666666", "#9c9c9c"
STAGE, LAKE, USE = "#e8f1fc", "#f3f3f3", "#e6f6f1"
STAGE_EDGE, LAKE_EDGE, USE_EDGE = "#257de0", "#9c9c9c", "#00896f"


def box(ax, x, y, w, h, title, lines, face, edge, title_size=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=face, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.62, "\n".join(lines), ha="center", va="top", fontsize=8.6, color=MUTED,
            linespacing=1.45)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.4, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 13.1)
    ax.set_ylim(-0.8, 6.6)
    ax.axis("off")

    ax.text(0.2, 6.3, "Cereal price forecasting pipeline", fontsize=15, fontweight="bold", color=INK, va="center")
    ax.text(0.2, 5.92, "One command runs every stage: python -m cerealcast.pipeline", fontsize=9.5,
            color=MUTED, va="center", family="monospace")

    # Row 1: source + five stages
    w, h, y, gap = 1.86, 1.55, 4.05, 0.3
    stages = [
        ("Source", ["Kaggle CSV", "360 monthly rows", "Feb 1992 - Jan 2022"], LAKE, LAKE_EDGE),
        ("01 Ingest", ["copy file untouched", "SHA-256 checksum", "row count"], STAGE, STAGE_EDGE),
        ("02 Validate", ["27 checks: columns,", "nulls, duplicates,", "gaps; errors stop run"], STAGE, STAGE_EDGE),
        ("03 Transform", ["wide to long format", "outlier flags", "lag + rolling features"], STAGE, STAGE_EDGE),
        ("04 Model", ["naive, seasonal naive,", "ETS, SARIMA", "rolling-origin backtest"], STAGE, STAGE_EDGE),
        ("05 Publish", ["forecasts + intervals", "backtest metrics", "to the marts zone"], STAGE, STAGE_EDGE),
    ]
    xs = [0.2 + i * (w + gap) for i in range(len(stages))]
    for x, (title, lines, face, edge) in zip(xs, stages):
        box(ax, x, y, w, h, title, lines, face, edge)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w + 0.03, y + h / 2, b - 0.03, y + h / 2)

    # Row 2: the lake
    ly, lh = 1.9, 1.5
    ax.add_patch(FancyBboxPatch((xs[1] - 0.12, ly - 0.62), xs[5] + w - xs[1] + 0.24, lh + 0.78,
                                boxstyle="round,pad=0.02,rounding_size=0.1", fc="none", ec=LAKE_EDGE, lw=1.1, ls="--"))
    ax.text(xs[1], ly - 0.36, "Data lake (Parquet files):  data/lake/ locally,  s3://henleyjt-s3/cereal-forecast/ on AWS",
            fontsize=9.5, color=INK, fontweight="bold", va="center")
    zones = [
        (xs[1], "raw/", ["original CSV,", "one folder per load date"]),
        (xs[2], "reports/validation/", ["check results", "for each run"]),
        (xs[3], "clean/", ["cereal_prices", "cereal_features"]),
        (xs[4], "manifests/", ["row counts, checksum", "and outputs per run"]),
        (xs[5], "marts/", ["forecasts", "backtest_metrics", "backtest_predictions"]),
    ]
    for x, title, lines in zones:
        box(ax, x, ly, w, lh, title, lines, LAKE, LAKE_EDGE, title_size=10)
    for i in (1, 2, 3, 5):
        arrow(ax, xs[i] + w / 2, y - 0.03, xs[i] + w / 2, ly + lh + 0.03)
    ax.annotate("", xy=(xs[4] + w / 2, ly + lh + 0.03), xytext=(xs[4] + w / 2, y - 0.03),
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.1, ls=":"))
    ax.text(xs[4] + w / 2 + 0.1, (y + ly + lh) / 2 + 0.12, "written by\nevery stage", fontsize=7.5, color=MUTED, va="center")

    # Row 3: consumers
    cy, ch, cw = -0.7, 1.25, w + 0.45
    uses = [
        (xs[1] + 0.9, "SQL layer", ["DuckDB reads the", "Parquet tables in place"]),
        (xs[1] + 0.9 + cw + 0.55, "Dashboard", ["Streamlit + Plotly: history,", "forecasts, backtest"]),
        (xs[1] + 0.9 + 2 * (cw + 0.55) + 0.6, "Reports", ["EDA and model charts in", "reports/eda, reports/model"]),
    ]
    for x, title, lines in uses:
        box(ax, x, cy, cw, ch, title, lines, USE, USE_EDGE, title_size=10)
    arrow(ax, uses[0][0] + cw / 2, ly - 0.66, uses[0][0] + cw / 2, cy + ch + 0.03)
    arrow(ax, uses[0][0] + cw + 0.03, cy + ch / 2, uses[1][0] - 0.03, cy + ch / 2)
    arrow(ax, uses[2][0] + cw / 2, ly - 0.66, uses[2][0] + cw / 2, cy + ch + 0.03)

    out = Path(__file__).resolve().parents[1] / "docs" / "pipeline_diagram.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
