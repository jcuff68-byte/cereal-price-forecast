# Forecasting Rice, Wheat, and Corn Prices

**Author:** Jacob Henley

**Code:** https://github.com/jcuff68-byte/cereal-price-forecast (public) · mirror: https://code.vt.edu/henleyjt/cereal-price-forecast (VT GitLab, private)

## Project's function

The project forecasts monthly rice, wheat and corn prices 6 to 12 months ahead and
reports how much confidence those forecasts deserve. Food buyers, aid programs and
farm planners need a price range to budget against, not a single guess. The problem
is that most price "forecasts" are never tested against data the model has not seen,
so this project builds the pipeline **and** the honest evaluation that goes with it.

## Dataset

Kaggle, [Cerial Prices Changes Within Last 30 Years](https://www.kaggle.com/datasets/timmofeyy/-cerial-prices-changes-within-last-30-years)
(user `timmofeyy`, version 1, 20 kB). 360 monthly rows from February 1992 to January
2022, one row per month, with nominal prices for wheat, rice and corn in USD per
metric ton plus an inflation rate and inflation-adjusted prices. The raw file is
committed at `data/raw/rice_wheat_corn_prices.csv` and never edited; provenance and
its SHA-256 are in `data/raw/README.md`.

## Pipeline / Architecture

**Pipeline: Batch-ML-Visualization**, the course pipeline instance for this project idea,
implemented in Python. `python -m cerealcast.pipeline` runs five stages in order
(Ingest, Validate, Transform, Model, Publish) and writes Parquet tables to a data lake
that is a local folder in `local` mode and `s3://henleyjt-s3/cereal-forecast/` in `aws`
mode. **Tools:** Python (pandas, statsmodels, pyarrow), Amazon S3, DuckDB for SQL,
Streamlit and Plotly for the dashboard, pytest for 18 tests, GitLab for version control.
Every run writes a manifest with the checksum, per-stage row counts and output paths.

> **Why DuckDB and not Athena.** The design called for the AWS Glue Data Catalog and
> Amazon Athena as the warehouse. The class AWS account allows S3 but denies Glue,
> Athena and CloudShell, so the SQL layer is DuckDB reading the same Parquet files in
> place, in-process and free. The Glue and Athena code is still in `load.py` and turns
> on with `warehouse: athena` in `config.yaml` on an account that permits it.

## Data Quality Assessment

Quality was assessed by 27 automated checks in `validate.py` that run before any
transformation and stop the pipeline on an error: required columns, numeric and
positive prices, valid year and month, no conflicting duplicate months, and no gap in
the monthly sequence longer than two months. **The data passed with 0 errors and 4
warnings.** All four warnings come from the last row (January 2022), which has no wheat
price and no inflation-adjusted prices, so wheat ends in December 2021 with 359 months
against 360 for rice and corn. There are no duplicate and no missing months, so nothing
was interpolated. A further 16 months are flagged as outliers (8 rice, 5 corn, 3 wheat)
by a rolling z-score on the monthly percent change; they are flagged and **kept**,
because spikes such as 2008 are real events, not errors. The upstream source behind the
Kaggle compilation is undocumented, which is the one provenance gap I could not close.

## Data Transformation Models used

**Transformations:** the wide file (one row per month, one column per cereal) is
reshaped to long format (`date`, `commodity`, `price_usd_ton`) giving 1,079 clean rows,
with outlier flags and a feature table of lags (1, 3, 6, 12 months), rolling means and
standard deviations, and calendar fields. Every feature uses only earlier months, and a
test enforces it. **Models:** naive, seasonal naive, ETS (damped trend, additive season)
and SARIMA, the last two on log prices, each evaluated on a rolling-origin backtest over
the final 72 months: 61 origins, horizons 1 to 12, models refitted at every origin, 732
scored forecasts per model and cereal, scored with MAE, RMSE and sMAPE.

**Result:** no model clearly beats the naive baseline. Backtest sMAPE over horizons
1 to 12 (lower is better):

| Cereal | Naive | Seasonal naive | ETS | SARIMA | Best | vs naive (MAE) |
|---|---|---|---|---|---|---|
| Corn | 10.86 | 11.87 | **10.54** | 11.01 | ETS | −3.8% |
| Rice | **7.88** | 9.35 | 10.68 | 8.21 | Naive | — |
| Wheat | **9.17** | 11.27 | 9.76 | 9.28 | Naive | — |

Monthly cereal prices behave close to a random walk and show little usable seasonality
(STL seasonal strength 0.12 for wheat, under 0.03 for rice and corn), so the statistical
models add almost nothing over "next month equals this month". The value is in the
intervals: 12 months out the 80% range runs roughly 25% below to 35% above the last
price, and in the backtest those intervals held the actual price 86% to 94% of the time.

**Special instructions:** none. No API key or account is needed — the dataset is
committed in the repository, and the whole project runs offline in `local` mode. AWS
credentials are needed only for the optional `--mode aws` run.

## Infographic

Architecture of the pipeline:

![Pipeline architecture](docs/pipeline_diagram.png)

Results of the engineering task:

![Results](docs/results_infographic.png)

## Code

- **GitHub (public):** https://github.com/jcuff68-byte/cereal-price-forecast
- **Virginia Tech GitLab (private mirror):** https://code.vt.edu/henleyjt/cereal-price-forecast

Both hold the same commit contents. Download either as a zip, unzip it and run the
quick start below. No external service, API key or account is required.

## Thorough Investigation

**Is the idea viable?** As a pipeline, yes; as a forecasting product, not in this form.
The engineering holds up: a clean copy of the repository reran end to end in about 40
seconds and reproduced the metrics file byte for byte, so the result is reproducible by
anyone. The modelling result is the honest finding — three statistical models could not
beat a one-line baseline — and that is worth knowing before anyone invests in a bigger
forecasting stack. I would continue the project as a **price monitoring and
range-estimation** service rather than a point-forecast service.

**Scaling up.** Nothing here is near a technical limit: the dataset is 20 kB and the
heaviest step is the 61-origin backtest at about 40 seconds on one core. The design
scales on two axes without a rewrite. *More data:* the lake is already partitioned
Parquet in S3, so adding commodities or daily prices means more files, not a new
architecture; past roughly 10 GB or many concurrent readers, DuckDB should give way to
Athena or Redshift Serverless, which the Glue code path already anticipates. *More runs:*
the pipeline is one idempotent command with a manifest per run, so it drops into Airflow,
Step Functions or EventBridge plus a Lambda container with no change to the stages.
The real cost of scaling is not compute, it is **data acquisition and operations**: a
licensed daily price feed, monitoring, and someone to own the alerts.

**Innovativeness.** Modest, and deliberately so. The forecasting methods are standard
and the architecture is a conventional medallion lake. What is less common in a student
project is the discipline around them: a validation gate that stops the run, a checksum
and manifest for every run, leakage-safe features enforced by a test, a rolling-origin
backtest rather than a single holdout, and a published baseline comparison that reports
a negative result instead of hiding it. The reusable idea is the evaluation harness, not
the models.

**Technical and platform concerns.** The main constraint was the class AWS account:
Glue, Athena, CloudShell, Lambda, DynamoDB and EMR are all denied, and only the S3
console is available with no access keys, so the lake files were uploaded by hand after
a local run and the `--mode aws` code path is written and reviewed but never executed
against live credentials. That is a deployment risk I cannot close from here. Beyond the
platform: the dataset ends in January 2022, so the forecasts cover 2022 rather than the
coming year; its upstream source is undocumented and unverified; and price history alone
can never anticipate the shocks (wars, export bans, weather) that drive the largest
moves, which is precisely why the intervals are wide and why point forecasts should not
be the product.

**Recommended next steps**, in order of value for effort:

1. **Make the data current.** Append monthly prices from the World Bank "Pink Sheet"
   commodity series as a second ingest source, join on the overlap, and report where the
   two sources disagree. This alone turns a 2022 exercise into a live forecast and closes
   the provenance gap.
2. **Run it in AWS for real.** On an account with programmatic access, run
   `--mode aws`, confirm the S3 and Athena paths, then schedule the pipeline monthly
   (EventBridge plus a Lambda container image) and add CI for the 18 tests.
3. **Change the target.** Since the level is close to a random walk, forecast what is
   actually predictable: volatility, the probability of a price exceeding a budget
   threshold, or the direction over 3 months. Score against the same backtest harness.
4. **Add drivers.** Oil prices, the US dollar index, stock-to-use ratios and El Niño
   indices as exogenous regressors are the first honest shot at beating the baseline.
5. **Only then invest in heavier models.** Gradient boosting or a global model across
   commodities is worth trying once there are more series and real drivers; on one
   30-year monthly series it would overfit.

---

## Quick start (local, no AWS)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# The Kaggle file is committed at data/raw/rice_wheat_corn_prices.csv.
python -m cerealcast.pipeline            # all five stages + EDA, about 40 s
python -m cerealcast.query               # SQL checks on the lake (DuckDB)
streamlit run dashboard/app.py           # dashboard at http://localhost:8501
pytest -q                                # 18 tests
```

No data yet? Test with synthetic data:

```bash
python scripts/make_sample_data.py
CEREAL_SOURCE_PATH=data/sample/cerial_sample.csv python -m cerealcast.pipeline
```

In local mode the "bucket" is the folder `data/lake/`, with the same layout as S3.

```
 data/raw/rice_wheat_corn_prices.csv
        |
  01 INGEST     -> <lake>/raw/cereal_prices/load_date=YYYY-MM-DD/   (untouched + SHA-256)
  02 VALIDATE   -> <lake>/reports/validation/<run_id>.json          (stops the run on errors)
  03 TRANSFORM  -> <lake>/clean/cereal_prices/    (long format, Parquet)
                   <lake>/clean/cereal_features/  (lags, rolling stats, calendar)
  EDA           -> reports/eda/*.png, *.csv
  04 MODEL      -> naive, seasonal-naive, ETS and SARIMA; rolling-origin backtest; reports/model/*.png
  05 PUBLISH    -> <lake>/marts/forecasts/, backtest_metrics/, backtest_predictions/
        |
  SQL layer     -> DuckDB reads the Parquet tables in place (python -m cerealcast.query)
  every run     -> <lake>/manifests/<run_id>.json (row counts per stage, checksum, outputs)
```

## Running against S3

The lake lives in the folder `cereal-forecast/` of the bucket `henleyjt-s3`
(`aws.bucket` and `aws.prefix` in `config.yaml`).

1. Get credentials on the machine that runs the pipeline: `aws configure`, or an
   EC2 instance role. Only S3 read and write on the bucket are needed.
2. Run the pipeline and the SQL checks against S3:
   ```bash
   python -m cerealcast.pipeline --mode aws
   python -m cerealcast.query --mode aws
   ```

On an account that allows Glue and Athena, set `warehouse: athena` (or
`CEREAL_WAREHOUSE=athena`) and the run also registers every table in the Glue
Data Catalog, so the same `sql/checks.sql` runs in the Athena console.
`infra/setup_aws.sh` creates a dedicated bucket, Glue database and Athena
workgroup for that case, and `infra/iam_policy.json` lists the permissions.

## What the stages do

| Stage | Module | Key rules |
|---|---|---|
| Ingest | `ingest.py` | Copies the CSV byte-for-byte to `raw/`, records checksum, rows, columns |
| Validate | `validate.py` | Required columns, numeric and positive prices, valid year/month, no conflicting duplicate months, monthly gaps no longer than 2 months. Errors stop the run; warnings are logged |
| Transform | `transform.py` | Builds dates, reshapes wide to long, fills gaps of 2 months or less by time interpolation (flagged `is_imputed`), flags outliers by rolling z-score of monthly % change (`is_outlier`, never deleted), builds leakage-safe lags and rolling features |
| Load | `load.py` | Parquet to the lake; optional Glue table registration and Athena query helper |
| SQL layer | `query.py` | DuckDB views over the Parquet tables, local or S3; runs `sql/checks.sql` |
| EDA | `eda.py` | Price history, real vs nominal, rolling volatility, YoY change, seasonal profile, STL, ACF/PACF, ADF tests, correlation, shock-window table |
| Model | `model.py` | Naive, seasonal-naive, ETS (damped trend, additive season) and SARIMA on log prices. Rolling-origin backtest over the last 72 months (61 origins, horizons 1 to 12), scored with MAE, RMSE and sMAPE. SARIMA order is picked by AIC on the first training window only. Best model per commodity = lowest sMAPE over horizons 1 to 12 |
| Publish | `pipeline.py` | Writes `forecasts`, `backtest_metrics` and `backtest_predictions` to `marts/` |
| Orchestration | `pipeline.py` | Runs stages in order and writes the run manifest |

## Dashboard

`streamlit run dashboard/app.py` opens a dashboard that reads the lake tables
through the DuckDB layer: last price, 6 and 12 month forecasts with 80% and 95%
intervals, and the backtest comparison for each cereal and model. Set
`CEREAL_MODE=aws` to read the Parquet files from S3.

![Dashboard](docs/dashboard.png)

## Layout

```
config.yaml            settings (mode, bucket, column mapping, thresholds)
src/cerealcast/        pipeline package
dashboard/             Streamlit dashboard
docs/                  pipeline diagram, results infographic, dashboard screenshot
scripts/               sample-data generator, diagram and infographic scripts
infra/                 AWS setup script and IAM policy for the Glue/Athena variant
sql/                   SQL checks (DuckDB or Athena)
tests/                 unit tests and an end-to-end local run
data/raw/              raw snapshot (committed)
reports/               EDA and model charts and tables from the latest run
```
