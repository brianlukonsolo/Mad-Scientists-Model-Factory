"""Small helpers for the file-based store: atomic JSON, ids and folder layout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows: a reader holds the file open for a moment
            time.sleep(0.05 * (attempt + 1))
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Cannot serialise {type(o).__name__}")


def slugify(text: str, fallback: str = "item") -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:48] or fallback


def next_number(counter_file: Path) -> int:
    """Increment and return a counter stored in a file (run numbers)."""
    with _lock:
        n = int(read_json(counter_file, 0)) + 1
        write_json(counter_file, n)
        return n


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


class Workspace:
    """Folder layout inside the workspace."""

    def __init__(self, root: Path):
        self.root = root
        self.datasets = root / "datasets"
        self.pipelines = root / "pipelines"
        self.runs = root / "runs"
        self.uploads = root / "uploads"
        for p in (self.datasets, self.pipelines, self.runs, self.uploads):
            p.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: int | str) -> Path:
        return self.runs / f"{int(run_id):05d}"

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets / dataset_id
