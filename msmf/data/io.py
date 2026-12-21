"""Read tabular files into flat pandas DataFrames."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SUPPORTED = {".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".parquet"}

# File stems that map to standard splits. Anything else becomes an extra evaluation set.
SPLIT_NAMES = {
    "train": "train", "training": "train",
    "dev": "dev", "val": "dev", "valid": "dev", "validation": "dev",
    "test": "test", "testing": "test",
}


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED


def split_for(path: Path) -> str:
    return SPLIT_NAMES.get(path.stem.lower(), path.stem.lower())


def read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif ext in (".jsonl", ".ndjson"):
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        df = pd.json_normalize(records)
    elif ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [data]
        df = pd.json_normalize(data)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    return flatten_complex(df)


def flatten_complex(df: pd.DataFrame) -> pd.DataFrame:
    """Store list and dict cells as JSON text so every column is a plain type."""
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().head(200)
            if any(isinstance(v, (list, dict)) for v in sample):
                df[col] = df[col].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    return df
