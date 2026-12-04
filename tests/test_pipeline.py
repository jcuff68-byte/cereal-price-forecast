"""Unit tests for validate and transform, plus a local end-to-end run.

    pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cerealcast.config import load_config  # noqa: E402
from cerealcast.transform import add_features, transform  # noqa: E402
from cerealcast.validate import parse_month, validate  # noqa: E402
from make_sample_data import make  # noqa: E402


@pytest.fixture
def cfg():
    return load_config(ROOT / "config.yaml")


@pytest.fixture
def raw():
    return make("2000-01", "2009-12")


def failed(report):
    return {c["name"] for c in report["checks"] if not c["passed"]}


def test_clean_sample_passes(raw, cfg):
    r = validate(raw, cfg)
    assert r["passed"], failed(r)


def test_missing_column_fails(raw, cfg):
    r = validate(raw.drop(columns=["Price_rice_ton"]), cfg)
    assert not r["passed"] and "required_columns" in failed(r)


def test_negative_price_fails(raw, cfg):
    raw.loc[5, "Price_corn_ton"] = -1
    assert "positive:Price_corn_ton" in failed(validate(raw, cfg))


def test_conflicting_duplicate_month_fails(raw, cfg):
    dup = raw.iloc[[10]].copy()
    dup["Price_wheat_ton"] += 50
    r = validate(pd.concat([raw, dup]), cfg)
    assert "unique_months" in failed(r)


def test_exact_duplicate_is_only_warning(raw, cfg):
    r = validate(pd.concat([raw, raw.iloc[[3]]]), cfg)
    assert r["passed"] and "exact_duplicates" in failed(r)


def test_long_gap_fails_short_gap_passes(raw, cfg):
    assert validate(raw.drop(index=[20, 21]), cfg)["passed"]
    assert "monthly_gaps" in failed(validate(raw.drop(index=[20, 21, 22, 23]), cfg))


def test_month_names_parse():
    assert parse_month(pd.Series(["Jan", "february", "12", 3])).tolist() == [1, 2, 12, 3]


def test_transform_long_shape_and_imputation(raw, cfg):
    gappy = raw.drop(index=[30])
    clean, features, info = transform(gappy, cfg)
    assert set(clean.commodity) == {"wheat", "rice", "corn"}
    assert len(clean) == 3 * len(raw)              # the dropped month is restored...
    assert info["rows_imputed"] == 3                # ...and flagged as imputed
    assert clean.groupby("commodity").date.apply(lambda d: d.is_monotonic_increasing).all()


def test_features_have_no_leakage(raw, cfg):
    clean, _, _ = transform(raw, cfg)
    f = add_features(clean, [1], [3])
    w = f[f.commodity == "wheat"].reset_index(drop=True)
    # roll_mean_3 at row i must equal the mean of rows i-3..i-1, never including row i
    i = 10
    assert np.isclose(w.loc[i, "roll_mean_3"], w.loc[i - 3:i - 1, "price_usd_ton"].mean())
    assert np.isclose(w.loc[i, "lag_1"], w.loc[i - 1, "price_usd_ton"])


def test_end_to_end_local(tmp_path, cfg, monkeypatch):
    src = tmp_path / "cerial.csv"
    make().to_csv(src, index=False)
    cfg["source"]["path"] = str(src)
    cfg["local"]["root"] = str(tmp_path / "lake")
    cfg["eda"]["output_dir"] = str(tmp_path / "eda")
    cfg["model"]["output_dir"] = str(tmp_path / "model")   # never write test charts into reports/
    cfg["model"].update(test_months=36, step_months=6)
    from cerealcast.pipeline import run

    m = run(cfg)
    assert m["status"] == "succeeded"
    assert (tmp_path / "lake/clean/cereal_prices/cereal_prices.parquet").exists()
    assert len(list((tmp_path / "lake/manifests").glob("*.json"))) == 1
    assert len(m["stages"]["eda"]["charts"]) >= 8
    assert (tmp_path / "lake/marts/forecasts/forecasts.parquet").exists()
    assert (tmp_path / "model/01_forecasts.png").exists()
    assert set(m["stages"]["model"]["best_model"]) == {"wheat", "rice", "corn"}


# ----------------------------------------------------------------- model stage

from cerealcast.model import (backtest_origins, fc_naive, fc_seasonal_naive,  # noqa: E402
                              run_models, score, to_series)


@pytest.fixture
def small_model_cfg(cfg):
    cfg["model"].update(test_months=24, step_months=6, min_train_months=60,
                        sarima_grid={"p": [0, 1], "d": 1, "q": [0], "P": [0], "D": 0, "Q": [0]})
    return cfg


def test_naive_repeats_last_value_and_intervals_widen(raw, cfg):
    clean, _, _ = transform(raw, cfg)
    y = to_series(clean, "wheat", "price_usd_ton")
    fc = fc_naive(y, 12)
    assert np.allclose(fc.forecast, y.iloc[-1])
    assert fc.index[0] == y.index[-1] + pd.offsets.MonthBegin(1)
    width = fc.hi95 - fc.lo95
    assert (width.diff().dropna() > 0).all() and (fc.lo95 < fc.lo80).all() and (fc.hi80 < fc.hi95).all()


def test_seasonal_naive_repeats_last_year(raw, cfg):
    clean, _, _ = transform(raw, cfg)
    y = to_series(clean, "corn", "price_usd_ton")
    fc = fc_seasonal_naive(y, 12)
    assert np.allclose(fc.forecast.to_numpy(), y.iloc[-12:].to_numpy())


def test_backtest_origins_leave_full_horizon(cfg):
    m = cfg["model"]
    origins = backtest_origins(360, m)
    assert origins[0] == 360 - m["test_months"] and origins[-1] + m["horizon"] <= 360


def test_backtest_uses_no_future_data(raw, small_model_cfg):
    """Changing prices after an origin must not change that origin's forecasts."""
    clean, _, _ = transform(raw, small_model_cfg)
    _, _, preds, _ = run_models(clean, small_model_cfg)
    first = preds.origin.min()
    shocked = clean.copy()
    shocked.loc[shocked.date > first, "price_usd_ton"] *= 3
    _, _, preds2, _ = run_models(shocked, small_model_cfg)
    a = preds[preds.origin == first].sort_values(["commodity", "model", "horizon"]).forecast.to_numpy()
    b = preds2[preds2.origin == first].sort_values(["commodity", "model", "horizon"]).forecast.to_numpy()
    assert np.allclose(a, b)


def test_run_models_outputs(raw, small_model_cfg):
    clean, _, _ = transform(raw, small_model_cfg)
    forecasts, metrics, preds, info = run_models(clean, small_model_cfg, "test")
    m = small_model_cfg["model"]
    assert len(forecasts) == 3 * len(m["models"]) * m["horizon"]
    assert forecasts.groupby("commodity").is_best.sum().eq(m["horizon"]).all()   # one best model each
    assert (forecasts.lo95 <= forecasts.forecast).all() and (forecasts.forecast <= forecasts.hi95).all()
    assert set(info["best_model"]) == {"wheat", "rice", "corn"}
    naive = metrics[metrics.model == "naive"]
    assert np.allclose(naive.mae_vs_naive_pct, 0)
    assert (metrics[["mae", "rmse", "smape"]] >= 0).all().all()


def test_score_known_values(cfg):
    preds = pd.DataFrame({"commodity": "wheat", "model": ["naive"] * 2 + ["ets"] * 2, "horizon": [1, 2] * 2,
                          "actual": [100.0, 100.0] * 2, "forecast": [110.0, 90.0, 100.0, 100.0],
                          "in_80": True, "in_95": True})
    m = score(preds, cfg["model"])
    row = m[(m.model == "naive") & (m.horizon_window == "1-12")].iloc[0]
    assert row.mae == pytest.approx(10) and row.rmse == pytest.approx(10)
    assert row.smape == pytest.approx((200 * 10 / 210 + 200 * 10 / 190) / 2)
    assert m[(m.model == "ets") & (m.horizon_window == "1-12")].iloc[0].mae_vs_naive_pct == pytest.approx(-100)


# ----------------------------------------------------------------- SQL layer (DuckDB)

def test_duckdb_queries_the_lake(tmp_path, cfg):
    from cerealcast.pipeline import run
    from cerealcast.query import query, split_statements

    src = tmp_path / "cerial.csv"
    make().to_csv(src, index=False)
    cfg["source"]["path"] = str(src)
    cfg["local"]["root"] = str(tmp_path / "lake")
    assert run(cfg, skip_eda=True, skip_model=True)["status"] == "succeeded"
    out = query("SELECT commodity, COUNT(*) AS n FROM cereal_prices GROUP BY commodity ORDER BY commodity", cfg)
    assert out.commodity.tolist() == ["corn", "rice", "wheat"] and out.n.nunique() == 1
    parts = split_statements("-- first\nSELECT 1;\n-- second\nSELECT 2;\n")
    assert [t for t, _ in parts] == ["first", "second"] and len(parts) == 2
