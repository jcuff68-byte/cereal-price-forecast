"""Storage layer: the same interface for a local folder and an S3 bucket.

Keys look like 'clean/cereal_prices/cereal_prices.parquet'. In local mode they
live under config local.root; in aws mode they are S3 object keys.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from .config import resolve


class Storage:
    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str: ...
    def read_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def uri(self, key: str) -> str: ...

    # helpers shared by both backends
    def write_parquet(self, key: str, df: pd.DataFrame) -> str:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False, engine="pyarrow")
        return self.write_bytes(key, buf.getvalue(), "application/vnd.apache.parquet")

    def read_parquet(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.read_bytes(key)), engine="pyarrow")

    def write_json(self, key: str, obj) -> str:
        return self.write_bytes(key, json.dumps(obj, indent=2, default=str).encode(), "application/json")


class LocalStorage(Storage):
    def __init__(self, root: str | Path):
        self.root = resolve(root)

    def _path(self, key: str) -> Path:
        return self.root / key

    def write_bytes(self, key, data, content_type="application/octet-stream"):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return self.uri(key)

    def read_bytes(self, key):
        return self._path(key).read_bytes()

    def exists(self, key):
        return self._path(key).exists()

    def uri(self, key):
        return str(self._path(key))


class S3Storage(Storage):
    def __init__(self, bucket: str, region: str, prefix: str = ""):
        import boto3  # imported here so local mode doesn't need AWS credentials

        self.bucket = bucket
        # Optional folder inside the bucket, so the lake can share a bucket with other work
        self.prefix = prefix.strip("/") + "/" if prefix and prefix.strip("/") else ""
        self.s3 = boto3.client("s3", region_name=region)

    def write_bytes(self, key, data, content_type="application/octet-stream"):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data, ContentType=content_type,
                           ServerSideEncryption="AES256")
        return self.uri(key)

    def read_bytes(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()

    def exists(self, key):
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=self.prefix + key)
            return True
        except ClientError:
            return False

    def uri(self, key):
        return f"s3://{self.bucket}/{self.prefix}{key}"


def get_storage(cfg: dict) -> Storage:
    if cfg["mode"] == "aws":
        return S3Storage(cfg["aws"]["bucket"], cfg["aws"]["region"], cfg["aws"].get("prefix", ""))
    return LocalStorage(cfg["local"]["root"])
