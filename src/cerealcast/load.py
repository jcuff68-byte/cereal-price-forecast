"""Load: write tables as Parquet to the lake and register them in the AWS Glue
Data Catalog so Athena can query them.

Each table lives in its own prefix (one Parquet file per run, overwritten), e.g.
  s3://<bucket>/clean/cereal_prices/cereal_prices.parquet
"""
from __future__ import annotations

import time

import pandas as pd

from .storage import Storage

# pandas dtype -> Athena/Glue type
_TYPE_MAP = {"int64": "bigint", "int32": "int", "float64": "double", "float32": "float",
             "bool": "boolean", "object": "string", "string": "string"}


def glue_type(dtype) -> str:
    s = str(dtype)
    if s.startswith("datetime64"):
        return "timestamp"
    return _TYPE_MAP.get(s, "string")


def write_table(df: pd.DataFrame, storage: Storage, zone: str, table: str) -> dict:
    key = f"{zone}/{table}/{table}.parquet"
    uri = storage.write_parquet(key, _parquet_safe(df))
    return {"table": table, "uri": uri, "location": uri.rsplit("/", 1)[0] + "/", "rows": len(df)}


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Athena reads Parquet timestamps reliably at millisecond precision."""
    out = df.copy()
    for c in out.columns:
        if str(out[c].dtype).startswith("datetime64"):
            out[c] = out[c].astype("datetime64[ms]")
    return out


def register_glue_table(df: pd.DataFrame, cfg: dict, table: str, location: str, description: str = "") -> None:
    """Create or replace an external Parquet table in the Glue Data Catalog."""
    import boto3

    glue = boto3.client("glue", region_name=cfg["aws"]["region"])
    db = cfg["aws"]["glue_database"]
    try:
        glue.get_database(Name=db)
    except glue.exceptions.EntityNotFoundException:
        glue.create_database(DatabaseInput={"Name": db, "Description": "Cereal price forecasting lake"})

    table_input = {
        "Name": table,
        "Description": description,
        "TableType": "EXTERNAL_TABLE",
        "Parameters": {"classification": "parquet", "EXTERNAL": "TRUE"},
        "StorageDescriptor": {
            "Columns": [{"Name": c, "Type": glue_type(t)} for c, t in df.dtypes.items()],
            "Location": location,
            "InputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
            "OutputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat",
            "SerdeInfo": {"SerializationLibrary": "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"},
        },
    }
    try:
        glue.update_table(DatabaseName=db, TableInput=table_input)
    except glue.exceptions.EntityNotFoundException:
        glue.create_table(DatabaseName=db, TableInput=table_input)


def athena_query(sql: str, cfg: dict, timeout_s: int = 120) -> pd.DataFrame:
    """Run a query in Athena and return the result as a DataFrame."""
    import boto3

    a = cfg["aws"]
    athena = boto3.client("athena", region_name=a["region"])
    qid = athena.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": a["glue_database"]},
        WorkGroup=a["athena_workgroup"],
        ResultConfiguration={"OutputLocation": a["athena_output"]},
    )["QueryExecutionId"]

    deadline = time.time() + timeout_s
    while True:
        status = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if status["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        if time.time() > deadline:
            athena.stop_query_execution(QueryExecutionId=qid)
            raise TimeoutError(f"Athena query {qid} timed out")
        time.sleep(1)
    if status["State"] != "SUCCEEDED":
        raise RuntimeError(f"Athena query {status['State']}: {status.get('StateChangeReason')}")

    rows, header, token = [], None, None
    while True:
        kw = {"QueryExecutionId": qid, **({"NextToken": token} if token else {})}
        res = athena.get_query_results(**kw)
        data = [[d.get("VarCharValue") for d in r["Data"]] for r in res["ResultSet"]["Rows"]]
        if header is None:
            header, data = data[0], data[1:]
        rows += data
        token = res.get("NextToken")
        if not token:
            break
    return pd.DataFrame(rows, columns=header)
