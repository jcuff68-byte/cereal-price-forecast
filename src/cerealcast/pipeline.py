"""Runs the pipeline end to end.

    python -m cerealcast.pipeline                 # mode from config.yaml (default: local)
    python -m cerealcast.pipeline --mode aws      # lake in S3 (plus Glue if warehouse: athena)
    python -m cerealcast.pipeline --skip-eda
    python -m cerealcast.pipeline --skip-model    # ingest to load only

Every run writes a manifest (row counts in/out of each stage, checksum, outputs)
to the manifests/ zone. That manifest is the provenance record for the run.
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid
from datetime import datetime, timezone

from .config import load_config
from .ingest import ingest
from .load import register_glue_table, write_table
from .storage import get_storage
from .transform import transform
from .validate import ValidationError, assert_valid, validate

log = logging.getLogger("cerealcast")


def run(cfg: dict, skip_eda: bool = False, skip_model: bool = False) -> dict:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    storage = get_storage(cfg)
    z = cfg["zones"]
    manifest = {"run_id": run_id, "mode": cfg["mode"], "started_at": datetime.now(timezone.utc).isoformat(),
                "stages": {}, "outputs": {}}
    # Glue + Athena are optional: with warehouse "duckdb" the Parquet files in the
    # lake are queried directly (see query.py) and no catalog is needed.
    use_glue = cfg["mode"] == "aws" and cfg.get("warehouse", "duckdb") == "athena"
    manifest["warehouse"] = cfg.get("warehouse", "duckdb")
    log.info("run %s (mode=%s, warehouse=%s)", run_id, cfg["mode"], manifest["warehouse"])

    try:
        # 01 ingest
        raw, info = ingest(cfg, storage, run_id)
        manifest["stages"]["ingest"] = info
        log.info("ingest: %s rows -> %s", info["rows"], info["raw_uri"])

        # 02 validate
        report = validate(raw, cfg)
        storage.write_json(f"{z['reports']}/validation/{run_id}.json", report)
        manifest["stages"]["validate"] = {k: v for k, v in report.items() if k != "checks"}
        for c in report["checks"]:
            if not c["passed"]:
                log.warning("check %s [%s]: %s", c["name"], c["severity"], c["detail"])
        assert_valid(report)
        log.info("validate: %d checks, %d warnings", report["n_checks"], report["n_warnings"])

        # 03 transform
        clean, features, tinfo = transform(raw, cfg)
        manifest["stages"]["transform"] = tinfo
        log.info("transform: %d clean rows (%d imputed, %d outliers flagged), %s to %s",
                 tinfo["rows_clean"], tinfo["rows_imputed"], tinfo["rows_outlier_flagged"],
                 tinfo["date_min"], tinfo["date_max"])

        # load to the lake (+ Glue catalog in aws mode)
        for df, table, desc in [
            (clean, "cereal_prices", "Cleaned monthly cereal prices, long format (USD per metric ton)"),
            (features, "cereal_features", "Cleaned prices plus lag, rolling and calendar features"),
        ]:
            out = write_table(df, storage, z["clean"], table)
            if use_glue:
                register_glue_table(df, cfg, table, out["location"], desc)
                out["glue_table"] = f"{cfg['aws']['glue_database']}.{table}"
            manifest["outputs"][table] = out
            log.info("load: %s (%d rows) -> %s", table, out["rows"], out["uri"])

        # EDA (charts are written locally under reports/eda for the report/slides)
        if not skip_eda:
            from .eda import run_eda

            eda_info = run_eda(clean, cfg)
            manifest["stages"]["eda"] = eda_info
            log.info("eda: %d charts -> %s", len(eda_info["charts"]), eda_info["output_dir"])

        # 04 model + 05 publish (forecasts and backtest results to the marts zone)
        if not skip_model:
            from .model import model_charts, run_models

            forecasts, metrics, preds, minfo = run_models(clean, cfg, run_id)
            manifest["stages"]["model"] = minfo
            log.info("model: best per commodity %s (%d backtest origins)", minfo["best_model"], minfo["backtest_origins"])
            for df, table, desc in [
                (forecasts, "forecasts", "Forecasts 1-12 months ahead per commodity and model, with 80/95% intervals"),
                (metrics, "backtest_metrics", "Rolling-origin backtest metrics (MAE, RMSE, sMAPE) per commodity, model and horizon window"),
                (preds, "backtest_predictions", "Every backtest forecast next to the actual price"),
            ]:
                out = write_table(df, storage, z["marts"], table)
                if use_glue:
                    register_glue_table(df, cfg, table, out["location"], desc)
                    out["glue_table"] = f"{cfg['aws']['glue_database']}.{table}"
                manifest["outputs"][table] = out
                log.info("publish: %s (%d rows) -> %s", table, out["rows"], out["uri"])
            if not skip_eda:
                cinfo = model_charts(clean, forecasts, metrics, preds, cfg)
                manifest["stages"]["model"]["charts"] = cinfo
                log.info("model charts: %d -> %s", len(cinfo["charts"]), cinfo["output_dir"])

        manifest["status"] = "succeeded"
    except ValidationError as e:
        manifest["status"] = "failed_validation"
        manifest["error"] = str(e)
        log.error(str(e))
    except Exception as e:  # record the failure, then re-raise
        manifest["status"] = "failed"
        manifest["error"] = repr(e)
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        uri = storage.write_json(f"{z['manifests']}/{run_id}.json", manifest)
        log.info("manifest -> %s", uri)
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Cereal price forecasting pipeline")
    p.add_argument("--config", help="path to config.yaml")
    p.add_argument("--mode", choices=["local", "aws"], help="override config mode")
    p.add_argument("--skip-eda", action="store_true", help="skip all charts")
    p.add_argument("--skip-model", action="store_true", help="stop after the clean tables are loaded")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import os

    if args.mode:
        os.environ["CEREAL_MODE"] = args.mode
    cfg = load_config(args.config)
    manifest = run(cfg, skip_eda=args.skip_eda, skip_model=args.skip_model)
    return 0 if manifest["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
