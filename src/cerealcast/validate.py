"""Stage 02 - Validate: check the raw table before anything is transformed.

Each check produces a result with a severity. Any failed 'error' check stops the
pipeline; 'warning' checks are recorded in the report and the run continues.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

MONTH_NAMES = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
MONTH_NAMES.update({k[:3]: v for k, v in list(MONTH_NAMES.items())})


class ValidationError(Exception):
    def __init__(self, report: dict):
        failed = [c for c in report["checks"] if not c["passed"] and c["severity"] == "error"]
        msg = "Validation failed:\n" + "\n".join(f"  - {c['name']}: {c['detail']}" for c in failed)
        super().__init__(msg)
        self.report = report


@dataclass
class Check:
    name: str
    passed: bool
    severity: str  # "error" | "warning"
    detail: str


def parse_month(series: pd.Series) -> pd.Series:
    """Accepts 1-12, '01', 'Jan' or 'January'. Unparseable values become NaN."""
    as_num = pd.to_numeric(series, errors="coerce")
    as_name = series.astype(str).str.strip().str.lower().map(MONTH_NAMES)
    return as_num.fillna(as_name)


def price_columns(cfg: dict) -> dict[str, str]:
    """{raw column name: description} for every price column in the config."""
    cols = {}
    for name, c in cfg["columns"]["commodities"].items():
        cols[c["nominal"]] = f"{name} nominal"
        if c.get("real"):
            cols[c["real"]] = f"{name} real"
    return cols


def validate(df: pd.DataFrame, cfg: dict) -> dict:
    vcfg, ccfg = cfg["validation"], cfg["columns"]
    checks: list[Check] = []
    ycol, mcol = ccfg["year"], ccfg["month"]
    pcols = price_columns(cfg)

    # 1. Schema
    required = [ycol, mcol, *pcols]
    missing = [c for c in required if c not in df.columns]
    checks.append(Check("required_columns", not missing, "error",
                        f"missing {missing}; file has {list(df.columns)}" if missing else "all present"))
    if missing:  # nothing else can be checked reliably
        return _report(df, checks)

    # 2. Row count
    checks.append(Check("min_rows", len(df) >= vcfg["min_rows"], "error", f"{len(df)} rows"))

    # 3. Year / month parse and range
    years = pd.to_numeric(df[ycol], errors="coerce")
    months = parse_month(df[mcol])
    bad_year = (~years.between(vcfg["min_year"], vcfg["max_year"])).sum()
    bad_month = (~months.between(1, 12)).sum()
    checks.append(Check("year_valid", bad_year == 0, "error", f"{bad_year} invalid year values"))
    checks.append(Check("month_valid", bad_month == 0, "error", f"{bad_month} invalid month values"))

    # 4. Prices numeric and positive (nulls checked separately)
    for col, desc in pcols.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        non_numeric = (vals.isna() & df[col].notna()).sum()
        non_positive = (vals <= 0).sum()
        checks.append(Check(f"numeric:{col}", non_numeric == 0, "error", f"{non_numeric} non-numeric values ({desc})"))
        checks.append(Check(f"positive:{col}", non_positive == 0, "error", f"{non_positive} values <= 0 ({desc})"))
        nulls = int(df[col].isna().sum())
        checks.append(Check(f"nulls:{col}", nulls == 0, "warning", f"{nulls} missing values ({desc})"))

    # 5. Duplicates
    exact_dupes = int(df.duplicated().sum())
    checks.append(Check("exact_duplicates", exact_dupes == 0, "warning",
                        f"{exact_dupes} exact duplicate rows (will be dropped)"))
    period = pd.PeriodIndex.from_fields(year=years.fillna(1900).astype(int),
                                        month=months.fillna(1).astype(int), freq="M")
    dedup = df.drop_duplicates()
    period_d = period[~df.duplicated().to_numpy()]
    conflicting = int(pd.Series(period_d).duplicated().sum())
    checks.append(Check("unique_months", conflicting == 0, "error",
                        f"{conflicting} months appear more than once with different values"))

    # 6. Gaps in the monthly sequence
    ps = pd.Series(period_d.unique()).sort_values()
    if len(ps) > 1:
        full = pd.period_range(ps.iloc[0], ps.iloc[-1], freq="M")
        missing_months = full.difference(pd.PeriodIndex(ps))
        longest = _longest_run(missing_months)
        checks.append(Check("monthly_gaps", longest <= vcfg["max_gap_months"], "error",
                            f"{len(missing_months)} missing months, longest gap {longest} "
                            f"(limit {vcfg['max_gap_months']})"))
        checks.append(Check("date_range", True, "warning", f"{ps.iloc[0]} to {ps.iloc[-1]} ({len(full)} months)"))

    # 7. Inflation column present (optional)
    infl = ccfg.get("inflation_rate")
    if infl:
        checks.append(Check("inflation_column", infl in df.columns, "warning",
                            "present" if infl in df.columns else f"{infl} not found; real prices only from file"))

    return _report(dedup if not missing else df, checks)


def _longest_run(periods: pd.PeriodIndex) -> int:
    if len(periods) == 0:
        return 0
    ords = sorted(p.ordinal for p in periods)
    best = run = 1
    for a, b in zip(ords, ords[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def _report(df: pd.DataFrame, checks: list[Check]) -> dict:
    errors = [c for c in checks if not c.passed and c.severity == "error"]
    warnings = [c for c in checks if not c.passed and c.severity == "warning"]
    return {
        "stage": "validate",
        "passed": not errors,
        "n_checks": len(checks),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "rows_checked": len(df),
        "checks": [asdict(c) for c in checks],
    }


def assert_valid(report: dict) -> None:
    if not report["passed"]:
        raise ValidationError(report)
