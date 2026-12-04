-- Checks on the lake tables. Standard SQL: runs in DuckDB
--   python -m cerealcast.query            (local lake)
--   python -m cerealcast.query --mode aws (Parquet files in S3)
-- and unchanged in the Athena console if the tables are registered in Glue.

-- 1. Row counts and date range per commodity (compare with the run manifest)
SELECT commodity,
       COUNT(*)                                  AS months,
       MIN(date)                                 AS first_month,
       MAX(date)                                 AS last_month,
       SUM(CASE WHEN is_imputed THEN 1 ELSE 0 END) AS imputed,
       SUM(CASE WHEN is_outlier THEN 1 ELSE 0 END) AS outliers
FROM cereal_prices
GROUP BY commodity
ORDER BY commodity;

-- 2. Latest 12 months of prices, side by side
SELECT date,
       MAX(CASE WHEN commodity = 'wheat' THEN price_usd_ton END) AS wheat,
       MAX(CASE WHEN commodity = 'rice'  THEN price_usd_ton END) AS rice,
       MAX(CASE WHEN commodity = 'corn'  THEN price_usd_ton END) AS corn
FROM cereal_prices
GROUP BY date
ORDER BY date DESC
LIMIT 12;

-- 3. Annual average price and year-over-year change
WITH yearly AS (
  SELECT commodity, year, AVG(price_usd_ton) AS avg_price
  FROM cereal_prices
  GROUP BY commodity, year
)
SELECT commodity, year, ROUND(avg_price, 1) AS avg_price,
       ROUND(100 * (avg_price / LAG(avg_price) OVER (PARTITION BY commodity ORDER BY year) - 1), 1) AS yoy_pct
FROM yearly
ORDER BY commodity, year;

-- 4. Months flagged as outliers (to review in the report)
SELECT commodity, date, price_usd_ton
FROM cereal_prices
WHERE is_outlier
ORDER BY date, commodity;

-- 5. Feature table sanity check: no lag values on the first row of each series
SELECT commodity, MIN(date) AS first_month,
       COUNT_IF(lag_1 IS NULL) AS rows_without_lag_1
FROM cereal_features
GROUP BY commodity;


-- Model outputs (marts zone)

-- Best model per commodity with its backtest scores over horizons 1 to 12
SELECT commodity, model, n_forecasts, ROUND(mae, 2) AS mae, ROUND(rmse, 2) AS rmse,
       ROUND(smape, 2) AS smape, ROUND(mae_vs_naive_pct, 1) AS mae_vs_naive_pct
FROM backtest_metrics
WHERE horizon_window = '1-12'
ORDER BY commodity, smape;

-- 6 and 12 month forecasts from the best model, with 80% and 95% intervals
SELECT commodity, model, date, horizon, ROUND(forecast, 1) AS forecast,
       ROUND(lo80, 1) AS lo80, ROUND(hi80, 1) AS hi80, ROUND(lo95, 1) AS lo95, ROUND(hi95, 1) AS hi95
FROM forecasts
WHERE is_best AND horizon IN (6, 12)
ORDER BY commodity, horizon;

-- Backtest error by horizon, recomputed in SQL from the raw backtest forecasts
SELECT commodity, model, horizon, COUNT(*) AS n, ROUND(AVG(ABS(forecast - actual)), 2) AS mae
FROM backtest_predictions
GROUP BY commodity, model, horizon
ORDER BY commodity, model, horizon;
