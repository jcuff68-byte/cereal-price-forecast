"""SQL layer: query the lake's Parquet tables with DuckDB.

DuckDB runs in-process and is free, so it stands in for Glue + Athena when the
AWS account does not allow them. Each table in the clean/ and marts/ zones is
exposed as a view, read straight from the Parquet files (local folder or S3).

    python -m cerealcast.query                         # run sql/checks.sql
    python -m cerealcast.query -c "SELECT * FROM forecasts WHERE is_best LIMIT 5"
    python -m cerealcast.query path/to/file.sql --mode aws
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from .config import PROJECT_ROOT, load_config, resolve

TABLES = {"cereal_prices": "clean", "cereal_features": "clean",
          "forecasts": "marts", "backtest_metrics": "marts", "backtest_predictions": "marts"}


def table_uri(cfg: dict, table: str) -> str:
    zone = cfg["zones"][TABLES[table]]
    key = f"{zone}/{table}/{table}.parquet"
    if cfg["mode"] == "aws":
        prefix = cfg["aws"].get("prefix", "").strip("/")
        return f"s3://{cfg['aws']['bucket']}/{prefix + '/' if prefix else ''}{key}"
    return str(resolve(cfg["local"]["root"]) / key)


def connect(cfg: dict):
    """DuckDB connection with one view per lake table."""
    import duckdb

    con = duckdb.connect()
    if cfg["mode"] == "aws":
        con.execute("INSTALL httpfs; LOAD httpfs;")
        # Uses the standard AWS credential chain (env vars, ~/.aws, instance role)
        con.execute(f"CREATE SECRET (TYPE s3, PROVIDER credential_chain, REGION '{cfg['aws']['region']}')")
    for table in TABLES:
        uri = table_uri(cfg, table)
        if cfg["mode"] == "local" and not os.path.exists(uri):
            continue  # e.g. marts tables before the model stage has run
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{uri}')")
    return con


def query(sql: str, cfg: dict) -> pd.DataFrame:
    return connect(cfg).execute(sql).df()


def split_statements(text: str) -> list[tuple[str, str]]:
    """Split a .sql file into (title, statement) pairs; the title is the comment above each."""
    out = []
    for chunk in text.split(";"):
        lines = [ln for ln in chunk.strip().splitlines() if ln.strip()]
        sql = "\n".join(ln for ln in lines if not ln.strip().startswith("--")).strip()
        if sql:
            comments = [ln.strip().lstrip("- ").strip() for ln in lines if ln.strip().startswith("--")]
            out.append((comments[-1] if comments else "", sql))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Query the lake with DuckDB")
    p.add_argument("file", nargs="?", default=str(PROJECT_ROOT / "sql" / "checks.sql"))
    p.add_argument("-c", "--command", help="run one SQL statement instead of a file")
    p.add_argument("--mode", choices=["local", "aws"])
    p.add_argument("--config")
    args = p.parse_args(argv)
    if args.mode:
        os.environ["CEREAL_MODE"] = args.mode
    cfg = load_config(args.config)
    con = connect(cfg)
    statements = [("", args.command)] if args.command else split_statements(open(args.file).read())
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 60):
        for title, sql in statements:
            if title:
                print(f"\n-- {title}")
            print(con.execute(sql).df().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
