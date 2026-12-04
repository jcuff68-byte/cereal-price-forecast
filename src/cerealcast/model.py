"""Stage 04 - Model: baselines, exponential smoothing and SARIMA.

For each commodity the stage:
  1. runs a rolling-origin backtest (expanding training window, forecasts 1..H
     months ahead from every origin) for every model,
  2. scores the forecasts with MAE, RMSE and sMAPE by horizon,
  3. picks the best model by sMAPE averaged over horizons 1..H,
  4. refits every model on the full history and forecasts H months ahead with
     80% and 95% prediction intervals.

No information from after a forecast origin is used: the SARIMA order is chosen
by AIC on the first training window only, and each origin's models are fitted
only on the months up to that origin.

ETS and SARIMA are fitted on log prices (prices are positive and their swings
scale with the level) and the forecasts are converted back to USD per ton.
"""
from __future__ import annotations

import itertools
import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger("cerealcast")

MODELS = ["naive", "seasonal_naive", "ets", "sarima"]
Z80, Z95 = 1.2815515655, 1.9599639845


# --------------------------------------------------------------------------- series

def to_series(clean: pd.DataFrame, commodity: str, price_col: str) -> pd.Series:
    """Monthly series for one commodity, trimmed to its first and last real value."""
    s = (clean[clean.commodity == commodity].set_index("date")[price_col].sort_index().astype(float))
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp()
    s = s.loc[s.first_valid_index(): s.last_valid_index()].asfreq("MS")
    if s.isna().any():  # transform already fills short gaps; this is a safety net
        s = s.interpolate(limit_direction="both")
    return s


def _future_index(y: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")


def _frame(idx, mean, lo80, hi80, lo95, hi95) -> pd.DataFrame:
    return pd.DataFrame({"forecast": np.asarray(mean, float), "lo80": np.asarray(lo80, float),
                         "hi80": np.asarray(hi80, float), "lo95": np.asarray(lo95, float),
                         "hi95": np.asarray(hi95, float)}, index=idx)


# --------------------------------------------------------------------------- models

def fc_naive(y: pd.Series, h: int, **_) -> pd.DataFrame:
    """Next months = last observed price. Interval from the spread of monthly log changes."""
    sd = np.log(y).diff().dropna().std()
    steps = np.arange(1, h + 1)
    mean = np.repeat(y.iloc[-1], h)
    se = sd * np.sqrt(steps)
    return _frame(_future_index(y, h), mean, mean * np.exp(-Z80 * se), mean * np.exp(Z80 * se),
                  mean * np.exp(-Z95 * se), mean * np.exp(Z95 * se))


def fc_seasonal_naive(y: pd.Series, h: int, season: int = 12, **_) -> pd.DataFrame:
    """Next months = the same month one year earlier."""
    sd = (np.log(y) - np.log(y).shift(season)).dropna().std()
    steps = np.arange(1, h + 1)
    mean = np.array([y.iloc[-season + ((k - 1) % season)] for k in steps])
    se = sd * np.sqrt((steps - 1) // season + 1)
    return _frame(_future_index(y, h), mean, mean * np.exp(-Z80 * se), mean * np.exp(Z80 * se),
                  mean * np.exp(-Z95 * se), mean * np.exp(Z95 * se))


def fc_ets(y: pd.Series, h: int, season: int = 12, **_) -> pd.DataFrame:
    """Exponential smoothing (additive error, damped additive trend, additive season) on log prices."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ETSModel(np.log(y), error="add", trend="add", damped_trend=True,
                       seasonal="add", seasonal_periods=season).fit(disp=False, maxiter=500)
        pred = fit.get_prediction(start=len(y), end=len(y) + h - 1)
        p80, p95 = pred.pred_int(alpha=0.20), pred.pred_int(alpha=0.05)
    return _frame(_future_index(y, h), np.exp(pred.predicted_mean), np.exp(p80.iloc[:, 0]),
                  np.exp(p80.iloc[:, 1]), np.exp(p95.iloc[:, 0]), np.exp(p95.iloc[:, 1]))


def _sarimax(y_log, order, seasonal_order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX(y_log, order=order, seasonal_order=seasonal_order,
                   enforce_stationarity=False, enforce_invertibility=False)


def select_sarima_order(y: pd.Series, mcfg: dict) -> tuple[tuple, tuple, float]:
    """Pick (p,d,q)(P,D,Q,s) by AIC over a small grid. Call this on training data only."""
    s = mcfg["season"]
    grid = mcfg["sarima_grid"]
    best = (None, None, np.inf)
    y_log = np.log(y)
    for (p, q), (P, Q) in itertools.product(
            itertools.product(grid["p"], grid["q"]), itertools.product(grid["P"], grid["Q"])):
        order, sorder = (p, grid["d"], q), (P, grid["D"], Q, s)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aic = _sarimax(y_log, order, sorder).fit(disp=False, maxiter=200).aic
        except Exception:  # some orders fail to converge; skip them
            continue
        if np.isfinite(aic) and aic < best[2]:
            best = (order, sorder, float(aic))
    if best[0] is None:
        best = ((0, 1, 1), (0, 0, 0, s), float("nan"))
    return best


def fc_sarima(y: pd.Series, h: int, order=(0, 1, 1), seasonal_order=(0, 0, 0, 12), **_) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = _sarimax(np.log(y), order, seasonal_order).fit(disp=False, maxiter=200)
        f = fit.get_forecast(h)
        c80, c95 = f.conf_int(alpha=0.20), f.conf_int(alpha=0.05)
    return _frame(_future_index(y, h), np.exp(f.predicted_mean), np.exp(c80.iloc[:, 0]),
                  np.exp(c80.iloc[:, 1]), np.exp(c95.iloc[:, 0]), np.exp(c95.iloc[:, 1]))


FORECASTERS = {"naive": fc_naive, "seasonal_naive": fc_seasonal_naive, "ets": fc_ets, "sarima": fc_sarima}


# --------------------------------------------------------------------------- backtest

def backtest_origins(n: int, mcfg: dict) -> list[int]:
    """Training lengths for each origin. Every origin has a full H months of actuals after it."""
    h, first = mcfg["horizon"], n - mcfg["test_months"]
    if first < mcfg["min_train_months"]:
        raise ValueError(f"Not enough history: {n} months, need {mcfg['min_train_months'] + mcfg['test_months']}")
    return list(range(first, n - h + 1, mcfg["step_months"]))


def backtest(y: pd.Series, commodity: str, mcfg: dict, sarima_orders: tuple) -> pd.DataFrame:
    h, season = mcfg["horizon"], mcfg["season"]
    rows = []
    for t in backtest_origins(len(y), mcfg):
        train, actual = y.iloc[:t], y.iloc[t:t + h]
        for name in mcfg["models"]:
            try:
                fc = FORECASTERS[name](train, h, season=season, order=sarima_orders[0],
                                       seasonal_order=sarima_orders[1])
            except Exception as e:  # a failed fit falls back to naive and is recorded
                log.warning("model %s failed for %s at origin %s: %r", name, commodity, train.index[-1].date(), e)
                fc = fc_naive(train, h)
            for k in range(h):
                rows.append({"commodity": commodity, "model": name, "origin": train.index[-1],
                             "date": actual.index[k], "horizon": k + 1, "actual": float(actual.iloc[k]),
                             "forecast": float(fc["forecast"].iloc[k]),
                             "in_80": bool(fc["lo80"].iloc[k] <= actual.iloc[k] <= fc["hi80"].iloc[k]),
                             "in_95": bool(fc["lo95"].iloc[k] <= actual.iloc[k] <= fc["hi95"].iloc[k])})
    return pd.DataFrame(rows)


def _score(g: pd.DataFrame) -> pd.Series:
    err = g["forecast"] - g["actual"]
    return pd.Series({
        "n_forecasts": len(g),
        "mae": err.abs().mean(),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "smape": float((200 * err.abs() / (g["forecast"].abs() + g["actual"].abs())).mean()),
        "coverage_80": g["in_80"].mean() * 100,
        "coverage_95": g["in_95"].mean() * 100,
    })


def score(preds: pd.DataFrame, mcfg: dict) -> pd.DataFrame:
    """Metrics per commodity and model for a few horizon windows, plus skill vs the naive baseline."""
    h = mcfg["horizon"]
    windows = {"1": (1, 1), f"1-{h // 2}": (1, h // 2), f"1-{h}": (1, h), str(h // 2): (h // 2, h // 2), str(h): (h, h)}
    out = []
    for label, (lo, hi) in windows.items():
        sub = preds[(preds.horizon >= lo) & (preds.horizon <= hi)]
        m = sub.groupby(["commodity", "model"])[["actual", "forecast", "in_80", "in_95"]].apply(_score).reset_index()
        m.insert(2, "horizon_window", label)
        out.append(m)
    m = pd.concat(out, ignore_index=True)
    m["n_forecasts"] = m["n_forecasts"].astype("int64")
    base = m[m.model == "naive"].set_index(["commodity", "horizon_window"])["mae"]
    m["mae_vs_naive_pct"] = [
        (row.mae / base.loc[(row.commodity, row.horizon_window)] - 1) * 100 for row in m.itertuples()]
    return m


def pick_best(metrics: pd.DataFrame, mcfg: dict) -> dict[str, str]:
    full = metrics[metrics.horizon_window == f"1-{mcfg['horizon']}"]
    return {c: g.sort_values("smape").iloc[0]["model"] for c, g in full.groupby("commodity")}


# --------------------------------------------------------------------------- stage

def run_models(clean: pd.DataFrame, cfg: dict, run_id: str = "") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Returns (forecasts, metrics, backtest_predictions, info)."""
    mcfg = cfg["model"]
    h, season = mcfg["horizon"], mcfg["season"]
    all_preds, all_fc, orders = [], [], {}
    for commodity in sorted(clean.commodity.unique()):
        y = to_series(clean, commodity, mcfg["target"])
        origins = backtest_origins(len(y), mcfg)
        order, sorder, aic = select_sarima_order(y.iloc[:origins[0]], mcfg)
        orders[commodity] = {"order": list(order), "seasonal_order": list(sorder), "aic_first_window": aic}
        log.info("model: %s SARIMA order %s x %s, %d backtest origins", commodity, order, sorder, len(origins))
        all_preds.append(backtest(y, commodity, mcfg, (order, sorder)))

        for name in mcfg["models"]:
            fc = FORECASTERS[name](y, h, season=season, order=order, seasonal_order=sorder).reset_index(names="date")
            fc.insert(0, "commodity", commodity)
            fc.insert(1, "model", name)
            fc.insert(3, "horizon", np.arange(1, h + 1))
            fc["last_observed_date"] = y.index[-1]
            fc["last_observed_price"] = float(y.iloc[-1])
            all_fc.append(fc)

    preds = pd.concat(all_preds, ignore_index=True)
    metrics = score(preds, mcfg)
    best = pick_best(metrics, mcfg)
    metrics["is_best"] = [best[c] == m for c, m in zip(metrics.commodity, metrics.model)]
    forecasts = pd.concat(all_fc, ignore_index=True)
    forecasts["is_best"] = [best[c] == m for c, m in zip(forecasts.commodity, forecasts.model)]
    forecasts["target"] = mcfg["target"]
    forecasts["run_id"] = run_id

    info = {"stage": "model", "target": mcfg["target"], "horizon": h, "models": list(mcfg["models"]),
            "backtest_origins": int(preds.groupby("commodity").origin.nunique().max()),
            "backtest_first_origin": str(preds.origin.min().date()),
            "backtest_last_origin": str(preds.origin.max().date()),
            "sarima_orders": orders, "best_model": best,
            "rows_forecasts": len(forecasts), "rows_metrics": len(metrics), "rows_backtest": len(preds)}
    return forecasts, metrics, preds, info


# --------------------------------------------------------------------------- charts

def model_charts(clean: pd.DataFrame, forecasts: pd.DataFrame, metrics: pd.DataFrame,
                 preds: pd.DataFrame, cfg: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .config import resolve

    mcfg = cfg["model"]
    out = resolve(mcfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    charts = []
    commodities = sorted(clean.commodity.unique())
    colors = {"naive": "#8a8a8a", "seasonal_naive": "#c9a227", "ets": "#2a7f62", "sarima": "#1f5fa8"}

    # 1. Forecast from the best model, with intervals
    fig, axes = plt.subplots(len(commodities), 1, figsize=(10, 3.2 * len(commodities)), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), commodities):
        y = to_series(clean, c, mcfg["target"]).iloc[-96:]
        f = forecasts[(forecasts.commodity == c) & forecasts.is_best]
        ax.plot(y.index, y.values, color="#222", lw=1.4, label="History")
        ax.fill_between(f.date, f.lo95, f.hi95, color="#1f5fa8", alpha=0.15, label="95% interval")
        ax.fill_between(f.date, f.lo80, f.hi80, color="#1f5fa8", alpha=0.30, label="80% interval")
        ax.plot(f.date, f.forecast, color="#1f5fa8", lw=1.8, label=f"Forecast ({f.model.iloc[0]})")
        ax.set_title(f"{c.capitalize()}: {mcfg['horizon']}-month forecast", loc="left", fontsize=11)
        ax.set_ylabel("USD per metric ton")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    p = out / "01_forecasts.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    charts.append(p.name)

    # 2. Backtest error by horizon
    fig, axes = plt.subplots(1, len(commodities), figsize=(4.2 * len(commodities), 3.6), sharey=False)
    by_h = (preds.assign(ae=(preds.forecast - preds.actual).abs())
            .groupby(["commodity", "model", "horizon"])["ae"].mean().reset_index())
    for ax, c in zip(np.atleast_1d(axes), commodities):
        for m in mcfg["models"]:
            g = by_h[(by_h.commodity == c) & (by_h.model == m)]
            ax.plot(g.horizon, g.ae, marker="o", ms=3, lw=1.4, color=colors.get(m), label=m)
        ax.set_title(c.capitalize(), loc="left", fontsize=11)
        ax.set_xlabel("Months ahead")
        ax.set_ylabel("Mean absolute error (USD/ton)")
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Backtest error grows with the forecast horizon", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    p = out / "02_backtest_error_by_horizon.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    charts.append(p.name)

    # 3. sMAPE comparison, horizons 1..H
    full = metrics[metrics.horizon_window == f"1-{mcfg['horizon']}"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(mcfg["models"])
    for i, m in enumerate(mcfg["models"]):
        g = full[full.model == m].set_index("commodity").reindex(commodities)
        x = np.arange(len(commodities)) + i * w
        bars = ax.bar(x, g.smape, w * 0.92, color=colors.get(m), label=m)
        for b, v in zip(bars, g.smape):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(commodities)) + 0.4 - w / 2)
    ax.set_xticklabels([c.capitalize() for c in commodities])
    ax.set_ylabel(f"sMAPE (%), horizons 1-{mcfg['horizon']}")
    ax.set_title("Model comparison on the rolling-origin backtest (lower is better)", loc="left", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, full.smape.max() * 1.12)
    ax.legend(fontsize=8, frameon=False, ncol=len(mcfg["models"]), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    p = out / "03_model_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    charts.append(p.name)

    metrics.round(3).to_csv(out / "backtest_metrics.csv", index=False)
    forecasts[forecasts.is_best].round({c: 2 for c in ["forecast", "lo80", "hi80", "lo95", "hi95"]}).to_csv(out / "best_forecasts.csv", index=False)
    return {"output_dir": str(out), "charts": charts}
