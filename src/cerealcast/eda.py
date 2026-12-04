"""Exploratory data analysis: charts and summary tables for the report.

Writes PNG charts and CSV tables to eda.output_dir:
  01_price_history.png         nominal price history, all three cereals
  02_real_vs_nominal.png       nominal vs inflation-adjusted, one panel per cereal
  03_rolling_volatility.png    12-month rolling std of monthly % change
  04_yoy_change.png            year-over-year % change
  05_seasonal_profile.png      average deviation from the 12-month mean, by month of year
  06_stl_<commodity>.png       STL decomposition (trend / seasonal / residual)
  07_acf_pacf_<commodity>.png  ACF and PACF of monthly log-differences
  08_correlation.png           correlation of monthly % changes
  summary_stats.csv, adf_tests.csv, shock_windows.csv
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.stattools import adfuller  # noqa: E402

from .config import resolve  # noqa: E402

# Fixed colour per commodity (validated categorical slots 1-3), never re-ordered.
COLORS = {"wheat": "#2a78d6", "rice": "#eb6834", "corn": "#1baf7a"}
INK, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#5f5e58", "#e1e0d9", "#c3c2b7", "#fcfcfb"

# Known market shock windows, used to annotate charts and summarise behaviour.
SHOCKS = {
    "2007-08 food price crisis": ("2007-01-01", "2008-12-01"),
    "2010-11 price spike": ("2010-07-01", "2011-06-01"),
    "2020-22 COVID / Ukraine": ("2020-03-01", "2022-12-01"),
}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 110,
    })


def _shade_shocks(ax, lo, hi):
    for name, (a, b) in SHOCKS.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if b >= lo and a <= hi:
            ax.axvspan(max(a, lo), min(b, hi), color="#8a897f", alpha=0.10, lw=0)


def _label_line_ends(ax, wide):
    """Direct labels at the right end of each line (identity is never colour alone)."""
    for c in wide.columns:
        s = wide[c].dropna()
        if len(s):
            ax.annotate(c.title(), (s.index[-1], s.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)


def _save(fig, out: Path, name: str, charts: list):
    fig.tight_layout()
    path = out / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    charts.append(str(path))


def run_eda(clean: pd.DataFrame, cfg: dict) -> dict:
    _style()
    out = resolve(cfg["eda"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    charts: list[str] = []

    df = clean.copy()
    df["date"] = pd.to_datetime(df["date"])
    commodities = [c for c in COLORS if c in df.commodity.unique()]
    wide = df.pivot(index="date", columns="commodity", values="price_usd_ton")[commodities]
    wide_real = df.pivot(index="date", columns="commodity", values="price_real_usd_ton")[commodities]
    pct = wide.pct_change()
    lo, hi = wide.index.min(), wide.index.max()

    # ---- summary statistics
    stats = wide.describe().T
    stats["first_month"] = [wide[c].first_valid_index().date() for c in commodities]
    stats["last_month"] = [wide[c].last_valid_index().date() for c in commodities]
    stats["first_price"] = [wide[c].dropna().iloc[0] for c in commodities]
    stats["last_price"] = [wide[c].dropna().iloc[-1] for c in commodities]
    stats["total_change_pct"] = (stats.last_price / stats.first_price - 1) * 100
    stats["monthly_vol_pct"] = pct.std() * 100
    stats["imputed_rows"] = df.groupby("commodity").is_imputed.sum()
    stats["outlier_rows"] = df.groupby("commodity").is_outlier.sum()
    stats.round(2).to_csv(out / "summary_stats.csv")

    # ---- 01 price history
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _shade_shocks(ax, lo, hi)
    for c in commodities:
        ax.plot(wide.index, wide[c], color=COLORS[c], label=c.title())
    _label_line_ends(ax, wide)
    ax.set_title("Monthly cereal prices (nominal USD per metric ton)")
    ax.set_ylabel("USD / metric ton")
    ax.legend(loc="upper left", ncol=3)
    ax.text(0, -0.13, "Shaded: 2007-08 food crisis, 2010-11 spike, 2020-22 COVID / Ukraine",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    _save(fig, out, "01_price_history.png", charts)

    # ---- 02 real vs nominal (small multiples, shared y)
    if wide_real.notna().any().any():
        fig, axes = plt.subplots(1, len(commodities), figsize=(11, 3.6), sharey=True)
        for ax, c in zip(np.atleast_1d(axes), commodities):
            ax.plot(wide.index, wide[c], color=COLORS[c], label="Nominal")
            ax.plot(wide_real.index, wide_real[c], color=COLORS[c], ls="--", lw=1.3, label="Inflation-adjusted")
            ax.set_title(c.title())
        np.atleast_1d(axes)[0].set_ylabel("USD / metric ton")
        np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
        _save(fig, out, "02_real_vs_nominal.png", charts)

    # ---- 03 rolling volatility
    vol = pct.rolling(12).std() * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    _shade_shocks(ax, lo, hi)
    for c in commodities:
        ax.plot(vol.index, vol[c], color=COLORS[c], label=c.title())
    _label_line_ends(ax, vol)
    ax.set_title("Volatility: 12-month rolling std of monthly % change")
    ax.set_ylabel("percentage points")
    ax.legend(loc="upper left", ncol=3)
    _save(fig, out, "03_rolling_volatility.png", charts)

    # ---- 04 year-over-year change
    yoy = wide.pct_change(12) * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    _shade_shocks(ax, lo, hi)
    ax.axhline(0, color=AXIS, lw=1)
    for c in commodities:
        ax.plot(yoy.index, yoy[c], color=COLORS[c], label=c.title(), lw=1.3)
    ax.set_title("Year-over-year change in price")
    ax.set_ylabel("% vs same month last year")
    ax.legend(loc="upper left", ncol=3)
    _save(fig, out, "04_yoy_change.png", charts)

    # ---- 05 seasonal profile: % deviation from centred 12-month mean, averaged by month
    dev = (wide / wide.rolling(12, center=True).mean() - 1) * 100
    prof = dev.groupby(dev.index.month).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhline(0, color=AXIS, lw=1)
    for c in commodities:
        ax.plot(prof.index, prof[c], color=COLORS[c], marker="o", ms=4, label=c.title())
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Seasonal profile: average % above/below the 12-month mean")
    ax.set_ylabel("% deviation")
    ax.legend(loc="upper left", ncol=3)
    _save(fig, out, "05_seasonal_profile.png", charts)
    prof.round(3).to_csv(out / "seasonal_profile.csv")

    # ---- 06 STL decomposition and 07 ACF/PACF, per commodity; ADF tests
    adf_rows = []
    for c in commodities:
        s = wide[c].dropna()
        logp = np.log(s)
        if len(s) >= 36:
            res = STL(logp, period=12, robust=True).fit()
            fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
            for ax, (lab, ser) in zip(axes, [("log price", logp), ("trend", res.trend),
                                              ("seasonal", res.seasonal), ("residual", res.resid)]):
                ax.plot(ser.index, ser, color=COLORS[c], lw=1.2)
                ax.set_ylabel(lab)
            axes[0].set_title(f"{c.title()}: STL decomposition of log price (period = 12 months)")
            _save(fig, out, f"06_stl_{c}.png", charts)
            seas_strength = max(0.0, 1 - res.resid.var() / (res.seasonal + res.resid).var())
            trend_strength = max(0.0, 1 - res.resid.var() / (res.trend + res.resid).var())
        else:
            seas_strength = trend_strength = np.nan

        d = logp.diff().dropna()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        nlags = min(36, len(d) // 2 - 1)
        plot_acf(d, ax=axes[0], lags=nlags, color=COLORS[c], vlines_kwargs={"colors": COLORS[c]})
        plot_pacf(d, ax=axes[1], lags=nlags, method="ywm", color=COLORS[c], vlines_kwargs={"colors": COLORS[c]})
        axes[0].set_title(f"{c.title()}: ACF of monthly log change")
        axes[1].set_title(f"{c.title()}: PACF of monthly log change")
        _save(fig, out, f"07_acf_pacf_{c}.png", charts)

        for label, ser in [("log level", logp), ("monthly log change", d)]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                stat, p, *_ = adfuller(ser, autolag="AIC")
            adf_rows.append({"commodity": c, "series": label, "adf_stat": round(stat, 3), "p_value": round(p, 4),
                             "stationary_5pct": p < 0.05})
        adf_rows[-1]["seasonal_strength"] = round(seas_strength, 3)
        adf_rows[-1]["trend_strength"] = round(trend_strength, 3)
    pd.DataFrame(adf_rows).to_csv(out / "adf_tests.csv", index=False)

    # ---- 08 correlation of monthly % changes
    corr = pct.corr()
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.grid(False)
    im = ax.imshow(corr.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(commodities)), [c.title() for c in commodities])
    ax.set_yticks(range(len(commodities)), [c.title() for c in commodities])
    for i in range(len(commodities)):
        for j in range(len(commodities)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else INK, fontsize=10)
    ax.set_title("Correlation of monthly % changes")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, out, "08_correlation.png", charts)
    corr.round(3).to_csv(out / "correlation.csv")

    # ---- shock windows summary
    rows = []
    for name, (a, b) in SHOCKS.items():
        w = wide.loc[a:b]
        if len(w) < 2:
            continue
        for c in commodities:
            s = w[c].dropna()
            rows.append({"window": name, "commodity": c, "start_price": round(s.iloc[0], 1),
                         "peak_price": round(s.max(), 1), "peak_month": s.idxmax().date(),
                         "peak_vs_start_pct": round((s.max() / s.iloc[0] - 1) * 100, 1)})
    pd.DataFrame(rows).to_csv(out / "shock_windows.csv", index=False)

    return {"stage": "eda", "output_dir": str(out), "charts": charts,
            "tables": ["summary_stats.csv", "seasonal_profile.csv", "adf_tests.csv", "correlation.csv",
                       "shock_windows.csv"]}


if __name__ == "__main__":
    from .config import load_config
    from .storage import get_storage

    cfg = load_config()
    clean = get_storage(cfg).read_parquet(f"{cfg['zones']['clean']}/cereal_prices/cereal_prices.parquet")
    info = run_eda(clean, cfg)
    print(f"{len(info['charts'])} charts written to {info['output_dir']}")
