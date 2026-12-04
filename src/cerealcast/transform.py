"""Stage 03 - Transform: raw wide table -> clean long series -> model features.

Outputs two tables:
  cereal_prices    one row per commodity per month (the cleaned series)
  cereal_features  cereal_prices + lags, rolling stats and calendar features
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .validate import parse_month

CLEAN_COLUMNS = ["date", "year", "month", "commodity", "price_usd_ton", "price_real_usd_ton",
                 "inflation_rate", "is_imputed", "is_outlier"]


def to_long(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wide (one row per month) -> long (one row per commodity per month)."""
    c = cfg["columns"]
    base = pd.DataFrame({
        "year": pd.to_numeric(df[c["year"]]).astype(int),
        "month": parse_month(df[c["month"]]).astype(int),
    })
    base["date"] = pd.to_datetime(dict(year=base.year, month=base.month, day=1))
    infl = c.get("inflation_rate")
    base["inflation_rate"] = pd.to_numeric(df[infl], errors="coerce") if infl in df.columns else np.nan

    frames = []
    for name, cols in c["commodities"].items():
        f = base.copy()
        f["commodity"] = name.strip().lower()
        f["price_usd_ton"] = pd.to_numeric(df[cols["nominal"]], errors="coerce")
        real = cols.get("real")
        f["price_real_usd_ton"] = pd.to_numeric(df[real], errors="coerce") if real in df.columns else np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def fill_gaps(long: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Reindex every commodity to a complete monthly calendar and interpolate
    short gaps. Imputed rows are flagged so they can be excluded or shown."""
    out = []
    for name, g in long.groupby("commodity", sort=False):
        g = g.drop_duplicates("date").set_index("date").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq="MS")
        g = g.reindex(idx)
        missing = g["price_usd_ton"].isna()
        for col in ("price_usd_ton", "price_real_usd_ton", "inflation_rate"):
            g[col] = g[col].interpolate(method="time", limit=max_gap, limit_area="inside")
        g["is_imputed"] = missing & g["price_usd_ton"].notna()
        g["commodity"] = name
        g.index.name = "date"
        out.append(g.reset_index())
    res = pd.concat(out, ignore_index=True)
    res["year"] = res["date"].dt.year
    res["month"] = res["date"].dt.month
    return res.dropna(subset=["price_usd_ton"])


def flag_outliers(long: pd.DataFrame, z: float, window: int) -> pd.DataFrame:
    """Flag (never delete) months whose % change is extreme versus the trailing
    window. Real shocks like 2008 or 2022 are kept in the data."""
    def _flag(g):
        chg = g["price_usd_ton"].pct_change()
        mu = chg.rolling(window, min_periods=12).mean().shift(1)
        sd = chg.rolling(window, min_periods=12).std().shift(1)
        score = (chg - mu) / sd
        return score.abs() > z

    long = long.sort_values(["commodity", "date"]).copy()
    long["is_outlier"] = long.groupby("commodity", group_keys=False)[["price_usd_ton"]].apply(_flag)
    long["is_outlier"] = long["is_outlier"].fillna(False).astype(bool)
    return long


def add_features(clean: pd.DataFrame, lags: list[int], windows: list[int]) -> pd.DataFrame:
    """Lag, rolling and calendar features. Rolling stats are shifted by one month
    so a row only uses information available before that month (no leakage)."""
    f = clean.sort_values(["commodity", "date"]).copy()
    g = f.groupby("commodity")["price_usd_ton"]
    for k in lags:
        f[f"lag_{k}"] = g.shift(k)
    for w in windows:
        f[f"roll_mean_{w}"] = g.transform(lambda s: s.shift(1).rolling(w).mean())
        f[f"roll_std_{w}"] = g.transform(lambda s: s.shift(1).rolling(w).std())
    f["pct_change_1m"] = g.pct_change(1)
    f["pct_change_12m"] = g.pct_change(12)
    f["log_price"] = np.log(f["price_usd_ton"])
    f["trend_idx"] = f.groupby("commodity").cumcount()
    f["month_sin"] = np.sin(2 * np.pi * f["month"] / 12)
    f["month_cos"] = np.cos(2 * np.pi * f["month"] / 12)
    return f


def transform(raw: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t = cfg["transform"]
    rows_in = len(raw)
    raw = raw.drop_duplicates()
    long = to_long(raw, cfg)
    filled = fill_gaps(long, cfg["validation"]["max_gap_months"])
    clean = flag_outliers(filled, t["outlier_z"], t["outlier_window"])
    clean = clean[CLEAN_COLUMNS].sort_values(["commodity", "date"]).reset_index(drop=True)
    features = add_features(clean, t["lags"], t["rolling_windows"])

    info = {
        "stage": "transform",
        "rows_in_raw": rows_in,
        "exact_duplicates_dropped": rows_in - len(raw),
        "rows_long": len(long),
        "rows_clean": len(clean),
        "rows_imputed": int(clean["is_imputed"].sum()),
        "rows_outlier_flagged": int(clean["is_outlier"].sum()),
        "date_min": str(clean["date"].min().date()),
        "date_max": str(clean["date"].max().date()),
        "per_commodity": {
            k: {"rows": int(len(v)), "first": str(v.date.min().date()), "last": str(v.date.max().date()),
                "imputed": int(v.is_imputed.sum()), "outliers": int(v.is_outlier.sum())}
            for k, v in clean.groupby("commodity")
        },
    }
    return clean, features, info
