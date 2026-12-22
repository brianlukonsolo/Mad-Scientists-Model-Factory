"""Read tabular files into flat pandas DataFrames."""

from __future__ import annotations

import json
import math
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


def parse_labels(v) -> list[str]:
    """The labels in one multi-label cell: a JSON list, or text separated by | ; or a comma."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    if isinstance(v, (list, tuple, set)):
        items = v
    else:
        s = str(v).strip()
        items = None
        if s.startswith("["):
            try:
                items = json.loads(s)
            except json.JSONDecodeError:
                items = None
        if not isinstance(items, list):
            sep = next((c for c in "|;," if c in s), None)
            items = s.split(sep) if sep else [s]
    return sorted({str(x).strip() for x in items if x is not None and str(x).strip()})


def holds_text(col: pd.Series) -> bool:
    """True for columns of strings or mixed objects (pandas 3 gives plain strings their own dtype)."""
    return pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col)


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
