"""Loads config.yaml and applies environment-variable overrides."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# env var -> (section, key); section None means top level
ENV_OVERRIDES = {
    "CEREAL_MODE": (None, "mode"),
    "CEREAL_WAREHOUSE": (None, "warehouse"),
    "CEREAL_SOURCE_PATH": ("source", "path"),
    "CEREAL_LAKE_ROOT": ("local", "root"),
    "CEREAL_BUCKET": ("aws", "bucket"),
    "CEREAL_PREFIX": ("aws", "prefix"),
    "AWS_REGION": ("aws", "region"),
    "CEREAL_GLUE_DATABASE": ("aws", "glue_database"),
    "CEREAL_ATHENA_WORKGROUP": ("aws", "athena_workgroup"),
    "CEREAL_ATHENA_OUTPUT": ("aws", "athena_output"),
}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for env, (section, key) in ENV_OVERRIDES.items():
        val = os.environ.get(env)
        if val:
            (cfg if section is None else cfg.setdefault(section, {}))[key] = val
    if cfg["mode"] not in ("local", "aws"):
        raise ValueError(f"mode must be 'local' or 'aws', got {cfg['mode']!r}")
    if cfg["mode"] == "aws" and "CHANGE-ME" in cfg["aws"]["bucket"]:
        raise ValueError("Set aws.bucket in config.yaml or the CEREAL_BUCKET env var before running in aws mode.")
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
