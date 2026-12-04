"""Stage 01 - Ingest: copy the untouched source CSV into the raw zone.

The raw file is never modified. Its SHA-256 checksum is recorded so later runs
can prove they used the same snapshot.
"""
from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone

import pandas as pd

from .config import resolve
from .storage import Storage


def ingest(cfg: dict, storage: Storage, run_id: str) -> tuple[pd.DataFrame, dict]:
    src = resolve(cfg["source"]["path"])
    if not src.exists():
        raise FileNotFoundError(
            f"Source file not found: {src}\n"
            f"Download it from {cfg['source']['url']} and save it there "
            "(or run scripts/make_sample_data.py to test with synthetic data)."
        )
    raw_bytes = src.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    load_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    key = f"{cfg['zones']['raw']}/cereal_prices/load_date={load_date}/{src.name}"
    uri = storage.write_bytes(key, raw_bytes, "text/csv")

    df = pd.read_csv(io.BytesIO(raw_bytes))
    df.columns = [c.strip() for c in df.columns]

    info = {
        "stage": "ingest",
        "source_file": src.name,
        "source_url": cfg["source"]["url"],
        "sha256": sha256,
        "bytes": len(raw_bytes),
        "rows": len(df),
        "columns": list(df.columns),
        "raw_uri": uri,
        "run_id": run_id,
    }
    return df, info
