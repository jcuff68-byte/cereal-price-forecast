"""Streamlit dashboard for the cereal price forecasts.

    streamlit run dashboard/app.py                      # reads the local lake (data/lake)
    CEREAL_MODE=aws streamlit run dashboard/app.py      # reads the Parquet files in S3

All data comes from the lake's Parquet tables through the DuckDB SQL layer
(cerealcast.query), the same tables the pipeline publishes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cerealcast.config import load_config  # noqa: E402
from cerealcast.query import connect  # noqa: E402

# Fixed colour per model, so a model keeps its colour in every chart
MODEL_COLORS = {"naive": "#257de0", "seasonal_naive": "#f47230", "ets": "#00b894", "sarima": "#f2a600"}
MODEL_LABELS = {"naive": "Naive", "seasonal_naive": "Seasonal naive", "ets": "ETS", "sarima": "SARIMA"}
HISTORY, FORECAST = "#666666", "#257de0"

st.set_page_config(page_title="Cereal price forecasts", layout="wide")


@st.cache_data(show_spinner="Loading tables from the lake")
def load_tables() -> dict[str, pd.DataFrame]:
    cfg = load_config()
    con = connect(cfg)
    tables = {
        "prices": "SELECT date, commodity, price_usd_ton, is_outlier, is_imputed FROM cereal_prices "
                  "WHERE price_usd_ton IS NOT NULL ORDER BY date",
        "forecasts": "SELECT * FROM forecasts ORDER BY commodity, model, horizon",
        "metrics": "SELECT * FROM backtest_metrics",
        "by_horizon": "SELECT commodity, model, horizon, COUNT(*) AS n, AVG(ABS(forecast - actual)) AS mae "
                      "FROM backtest_predictions GROUP BY commodity, model, horizon ORDER BY horizon",
    }
    out = {name: con.execute(sql).df() for name, sql in tables.items()}
    out["source"] = pd.DataFrame({"mode": [cfg["mode"]]})
    return out


def base_layout(fig: go.Figure, ytitle: str, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), yaxis_title=ytitle,
                      xaxis_title=None)
    return fig


try:
    t = load_tables()
except Exception as e:  # the lake is empty until the pipeline has run
    st.error(f"Could not read the lake tables. Run `python -m cerealcast.pipeline` first.\n\n{e}")
    st.stop()

prices, forecasts, metrics, by_h = t["prices"], t["forecasts"], t["metrics"], t["by_horizon"]
commodities = sorted(forecasts.commodity.unique())
horizon_max = int(forecasts.horizon.max())

# ------------------------------------------------------------------ filters
st.title("Cereal price forecasts")
c1, c2, c3 = st.columns([1, 1, 2])
commodity = c1.selectbox("Commodity", commodities, format_func=str.capitalize)
best = forecasts[(forecasts.commodity == commodity) & forecasts.is_best].model.iloc[0]
models = list(MODEL_LABELS)
model = c2.selectbox("Forecast model", models, index=models.index(best),
                     format_func=lambda m: MODEL_LABELS[m] + (" (best in backtest)" if m == best else ""))
years = c3.slider("Years of history shown", 2, 30, 8)

hist = prices[prices.commodity == commodity]
fc = forecasts[(forecasts.commodity == commodity) & (forecasts.model == model)]
m_all = metrics[(metrics.commodity == commodity) & (metrics.horizon_window == f"1-{horizon_max}")]
m_sel = m_all[m_all.model == model].iloc[0]
last_date, last_price = hist.date.iloc[-1], hist.price_usd_ton.iloc[-1]
st.caption(f"Monthly prices in USD per metric ton, {prices.date.min():%b %Y} to {prices.date.max():%b %Y} "
           f"(Kaggle snapshot). The data ends in {last_date:%B %Y} for {commodity}, so the forecast covers "
           f"{fc.date.min():%b %Y} to {fc.date.max():%b %Y}. Source: {t['source']['mode'].iloc[0]} lake.")

# ------------------------------------------------------------------ headline numbers
k = st.columns(4)
k[0].metric(f"Last price ({last_date:%b %Y})", f"${last_price:,.0f}")
for col, h in zip(k[1:3], (horizon_max // 2, horizon_max)):
    row = fc[fc.horizon == h].iloc[0]
    col.metric(f"{h}-month forecast ({row.date:%b %Y})", f"${row.forecast:,.0f}",
               f"{(row.forecast / last_price - 1) * 100:+.1f}% vs last price", delta_color="off",
               help=f"80% interval ${row.lo80:,.0f} to ${row.hi80:,.0f}; 95% interval ${row.lo95:,.0f} to ${row.hi95:,.0f}")
k[3].metric("Backtest error (sMAPE)", f"{m_sel.smape:.1f}%",
            f"{m_sel.mae_vs_naive_pct:+.1f}% MAE vs naive", delta_color="off",
            help=f"Average over horizons 1 to {horizon_max} months, {int(m_sel.n_forecasts)} forecasts")

# ------------------------------------------------------------------ history + forecast
st.subheader(f"{commodity.capitalize()}: history and {horizon_max}-month forecast")
h = hist[hist.date >= last_date - pd.DateOffset(years=years)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=list(fc.date) + list(fc.date[::-1]), y=list(fc.hi95) + list(fc.lo95[::-1]), fill="toself",
                         fillcolor="rgba(37,125,224,0.12)", line=dict(width=0), name="95% interval", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=list(fc.date) + list(fc.date[::-1]), y=list(fc.hi80) + list(fc.lo80[::-1]), fill="toself",
                         fillcolor="rgba(37,125,224,0.25)", line=dict(width=0), name="80% interval", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=h.date, y=h.price_usd_ton, mode="lines", name="History", line=dict(color=HISTORY, width=2),
                         hovertemplate="$%{y:,.0f}"))
fig.add_trace(go.Scatter(x=fc.date, y=fc.forecast, mode="lines", name=f"Forecast ({MODEL_LABELS[model]})",
                         line=dict(color=FORECAST, width=2), customdata=fc[["lo80", "hi80"]],
                         hovertemplate="$%{y:,.0f} (80%: $%{customdata[0]:,.0f} to $%{customdata[1]:,.0f})"))
st.plotly_chart(base_layout(fig, "USD per metric ton", 420), width="stretch")
with st.expander("Forecast table"):
    st.dataframe(fc[["date", "horizon", "forecast", "lo80", "hi80", "lo95", "hi95"]].round({c: 1 for c in ["forecast", "lo80", "hi80", "lo95", "hi95"]}), hide_index=True,
                 width="stretch", column_config={"date": st.column_config.DateColumn(format="MMM YYYY")})

# ------------------------------------------------------------------ model comparison
left, right = st.columns(2)
with left:
    st.subheader("Backtest: which model is most accurate?")
    st.caption(f"sMAPE over horizons 1 to {horizon_max} months on the rolling-origin backtest. Lower is better.")
    m_sorted = m_all.sort_values("smape", ascending=False)
    fig = go.Figure(go.Bar(x=m_sorted.smape, y=[MODEL_LABELS[m] for m in m_sorted.model], orientation="h",
                           marker=dict(color=[MODEL_COLORS[m] for m in m_sorted.model], cornerradius=4),
                           text=[f"{v:.1f}%" for v in m_sorted.smape], textposition="outside",
                           textfont=dict(color=None), width=0.55, hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig = base_layout(fig, None, 300)
    fig.update_layout(hovermode="closest", xaxis_title="sMAPE (%)",
                      xaxis_range=[0, float(m_sorted.smape.max()) * 1.18])
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Backtest: error grows with the horizon")
    st.caption("Mean absolute error in USD per ton by months ahead.")
    fig = go.Figure()
    for mname in models:
        g = by_h[(by_h.commodity == commodity) & (by_h.model == mname)]
        fig.add_trace(go.Scatter(x=g.horizon, y=g.mae, mode="lines+markers", name=MODEL_LABELS[mname],
                                 line=dict(color=MODEL_COLORS[mname], width=2), marker=dict(size=6),
                                 hovertemplate="$%{y:,.1f}"))
    fig = base_layout(fig, "MAE (USD per ton)", 300)
    fig.update_layout(xaxis_title="Months ahead", xaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch")

with st.expander("Backtest metrics table (all horizon windows)"):
    show = metrics[metrics.commodity == commodity].copy()
    show["model"] = show.model.map(MODEL_LABELS)
    st.dataframe(show[["model", "horizon_window", "n_forecasts", "mae", "rmse", "smape", "coverage_80",
                       "coverage_95", "mae_vs_naive_pct", "is_best"]].round(2), hide_index=True,
                 width="stretch")

st.caption("Models: naive (next month = last month), seasonal naive (same month last year), ETS (exponential "
           "smoothing, damped trend, additive season) and SARIMA, the last two fitted on log prices. "
           "Monthly cereal prices behave close to a random walk, so the naive baseline is hard to beat.")
