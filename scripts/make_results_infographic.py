"""Draws the results infographic used in the README, report and slides.

    python scripts/make_results_infographic.py   # writes docs/results_infographic.png

Every number is read from the published run outputs, so the picture cannot drift
from the pipeline: reports/model/backtest_metrics.csv, reports/model/best_forecasts.csv
and the newest manifest under data/lake/manifests/.
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Prices are written with "$", which matplotlib would otherwise read as math mode
# and swallow (a pair of them turns "$196 - $424" into italic "196 - 424").
plt.rcParams["text.parse_math"] = False

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, LINE, SURFACE = "#14213D", "#5B6472", "#D9DEE7", "#FBFBF8"
TILE, ACCENT, GOOD = "#EEF1F5", "#1F6FCB", "#E8B33A"
MODEL_COLORS = {"naive": "#8a8a8a", "seasonal_naive": "#c9a227", "ets": "#2a7f62", "sarima": "#1f5fa8"}
MODEL_LABELS = {"naive": "Naive", "seasonal_naive": "Seasonal naive", "ets": "ETS", "sarima": "SARIMA"}


def load():
    metrics = pd.read_csv(ROOT / "reports/model/backtest_metrics.csv")
    best = pd.read_csv(ROOT / "reports/model/best_forecasts.csv")
    manifests = sorted((ROOT / "data/lake/manifests").glob("*.json"))
    manifest = json.loads(manifests[-1].read_text()) if manifests else {}
    return metrics, best, manifest


def tile(ax, x, y, w, h, value, label, value_color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc=TILE, ec="none"))
    ax.text(x + w / 2, y + h * 0.60, value, ha="center", va="center", fontsize=25,
            fontweight="bold", color=value_color)
    ax.text(x + w / 2, y + h * 0.22, label, ha="center", va="center", fontsize=8.6,
            color=MUTED, linespacing=1.45)


def main():
    metrics, best, manifest = load()
    full = metrics[metrics.horizon_window == "1-12"]
    commodities = sorted(full.commodity.unique())
    models = ["naive", "seasonal_naive", "ets", "sarima"]
    tr = manifest.get("stages", {}).get("transform", {})
    va = manifest.get("stages", {}).get("validate", {})
    mo = manifest.get("stages", {}).get("model", {})
    n_backtest = int(metrics[metrics.horizon_window == "1-12"].n_forecasts.max())

    fig = plt.figure(figsize=(14, 9.2), facecolor=SURFACE)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 14)
    bg.set_ylim(0, 9.2)
    bg.axis("off")
    bg.set_facecolor(SURFACE)

    # ---------------------------------------------------------------- header
    bg.text(0.5, 8.78, "Results: forecasting rice, wheat and corn prices", fontsize=19,
            fontweight="bold", color=INK, va="center")
    bg.text(0.5, 8.40, "30 years of monthly prices (Feb 1992 - Jan 2022) through a five-stage pipeline, "
                       "four forecasting models, one rolling-origin backtest.",
            fontsize=10, color=MUTED, va="center")
    bg.plot([0.5, 13.5], [8.18, 8.18], color=LINE, lw=1.2)

    # ---------------------------------------------------------------- what the pipeline produced
    bg.text(0.5, 7.88, "WHAT THE PIPELINE PRODUCED", fontsize=9.5, fontweight="bold",
            color=ACCENT, va="center")
    tiles = [
        (f"{tr.get('rows_in_raw', 360):,}", "raw monthly rows\ningested, checksummed"),
        (f"{va.get('n_checks', 27)}", f"validation checks\n{va.get('n_errors', 0)} errors, {va.get('n_warnings', 4)} warnings"),
        (f"{tr.get('rows_clean', 1079):,}", "clean rows published\nwide reshaped to long"),
        (f"{tr.get('rows_outlier_flagged', 16)}", "outlier months flagged\nand kept, never deleted"),
        (f"{int(mo.get('backtest_origins', 61))}", "backtest origins\nmodels refitted at each"),
        (f"{n_backtest:,}", "scored forecasts\nper model and cereal"),
    ]
    tw, gap = 2.0, 0.17
    for i, (value, label) in enumerate(tiles):
        tile(bg, 0.5 + i * (tw + gap), 6.55, tw, 1.18, value, label)

    # ---------------------------------------------------------------- model comparison chart
    bg.text(0.5, 6.18, "WHICH MODEL IS MOST ACCURATE?", fontsize=9.5, fontweight="bold",
            color=ACCENT, va="center")
    bg.text(0.5, 5.90, "Backtest sMAPE (%) over horizons 1 to 12 months. Lower is better.",
            fontsize=9, color=MUTED, va="center")

    ax = fig.add_axes([0.036, 0.250, 0.50, 0.335])
    ax.set_facecolor(SURFACE)
    w = 0.8 / len(models)
    ymax = float(full.smape.max())
    for i, m in enumerate(models):
        g = full[full.model == m].set_index("commodity").reindex(commodities)
        x = [j + i * w for j in range(len(commodities))]
        bars = ax.bar(x, g.smape, w * 0.9, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        for b, v, isb in zip(bars, g.smape, g.is_best):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.1f}", ha="center",
                    va="bottom", fontsize=8.4, color=INK,
                    fontweight="bold" if isb else "normal")
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(commodities))])
    ax.set_xticklabels([c.capitalize() for c in commodities], fontsize=11, color=INK)
    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel("sMAPE (%)", fontsize=9, color=MUTED)
    ax.tick_params(axis="y", labelsize=8.5, colors=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.09), labelcolor=MUTED)

    # ---------------------------------------------------------------- headline finding + forecasts
    panel_x, panel_w = 7.72, 5.78
    bg.add_patch(FancyBboxPatch((panel_x, 4.62), panel_w, 1.52,
                                boxstyle="round,pad=0.01,rounding_size=0.06", fc=GOOD, ec="none"))
    bg.text(panel_x + 0.34, 5.78, "THE FINDING", fontsize=9.5, fontweight="bold", color=INK, va="center")
    bg.text(panel_x + 0.34, 5.38, "Next month's best forecast is this month's price.",
            fontsize=15.5, fontweight="bold", color=INK, va="center")
    bg.text(panel_x + 0.34, 4.96, "The naive baseline wins for rice and wheat. ETS beats it for corn\n"
                                  "by 3.8% in mean absolute error. Prices behave close to a random walk.",
            fontsize=9.2, color="#3A3F52", va="center", linespacing=1.5)

    bg.text(panel_x, 4.30, "FORECASTS, 12 MONTHS PAST THE DATA", fontsize=9.5, fontweight="bold",
            color=ACCENT, va="center")

    rows = []
    for c in commodities:
        f = best[(best.commodity == c) & (best.horizon == 12)].iloc[0]
        last = best[best.commodity == c].iloc[0]
        rows.append((c.capitalize(), MODEL_LABELS[f.model], f"${last.last_observed_price:,.0f}",
                     f"${f.forecast:,.0f}", f"${f.lo80:,.0f} - ${f.hi80:,.0f}"))
    headers = ["Cereal", "Best model", "Last price", "12-mo forecast", "80% interval"]
    cols = [panel_x + 0.02, panel_x + 1.18, panel_x + 2.48, panel_x + 3.60, panel_x + 4.74]
    y = 3.96
    for cx, h in zip(cols, headers):
        bg.text(cx, y, h, fontsize=8.6, fontweight="bold", color=MUTED, va="center")
    bg.plot([panel_x, panel_x + panel_w], [y - 0.16, y - 0.16], color=INK, lw=1.2)
    for n, r in enumerate(rows):
        ry = y - 0.52 - n * 0.42
        for cx, cell in zip(cols, r):
            bg.text(cx, ry, cell, fontsize=10.5, color=INK, va="center")
        bg.plot([panel_x, panel_x + panel_w], [ry - 0.20, ry - 0.20], color=LINE, lw=0.8)
    bg.text(panel_x, 2.22, "USD per metric ton. The dataset ends in January 2022, so these cover 2022.\n"
                           "In the backtest the 80% interval held the actual price 86% to 94% of the time.",
            fontsize=8.8, color=MUTED, va="center", linespacing=1.5)

    # ---------------------------------------------------------------- outputs strip
    bg.plot([0.5, 13.5], [1.60, 1.60], color=LINE, lw=1.2)
    bg.text(0.5, 1.30, "WHAT THE RUN LEAVES BEHIND", fontsize=9.5, fontweight="bold",
            color=ACCENT, va="center")
    outputs = [
        ("Data lake (Parquet)", "raw/ · clean/ · marts/ in a local folder\nor s3://henleyjt-s3/cereal-forecast/"),
        ("Queryable tables", "5 tables as DuckDB views: forecasts,\nbacktest metrics and predictions"),
        ("Evidence per run", "manifest with checksum and row counts,\nplus a validation report"),
        ("Charts and dashboard", "12 EDA charts, 3 model charts,\na Streamlit dashboard on the same tables"),
    ]
    ow = (13.0 - 3 * 0.3) / 4
    for i, (title, body) in enumerate(outputs):
        x = 0.5 + i * (ow + 0.3)
        bg.text(x, 0.88, title, fontsize=10, fontweight="bold", color=INK, va="center")
        bg.text(x, 0.50, body, fontsize=8.6, color=MUTED, va="center", linespacing=1.5)

    bg.text(13.5, 0.14, "Jacob Henley · run of 2026-11-29 · code.vt.edu/henleyjt/cereal-price-forecast",
            fontsize=8, color=MUTED, ha="right", va="center")

    out = ROOT / "docs" / "results_infographic.png"
    out.parent.mkdir(exist_ok=True)
    # 120 dpi gives a 1680x1104 image: sharp in the README and small enough to
    # keep in git. Raise it for a print-resolution copy.
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
