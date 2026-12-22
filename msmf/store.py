"""Small helpers for the file-based store: atomic JSON, ids and folder layout."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no flock; MSMF runs in Linux containers
    fcntl = None

_lock = threading.Lock()

# Who is acting: "person" for the canvas and REST, "agent" for MCP, "msmf" for the factory itself.
ACTOR: contextvars.ContextVar[str] = contextvars.ContextVar("msmf_actor", default="msmf")


class FileLock:
    """An flock on a file. It works between threads, processes and containers that share a volume."""

    def __init__(self, path: Path):
        self.path, self._f = path, None

    def acquire(self, blocking: bool = True) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115 - held until release()
        if fcntl:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except OSError:
                f.close()
                return False
        self._f = f
        return True

    def release(self) -> None:
        if self._f:
            self._f.close()  # closing drops the lock
            self._f = None


@contextlib.contextmanager
def locked(path: Path):
    lock = FileLock(path)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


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
    with _lock, locked(counter_file.with_suffix(".lock")):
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
        self.locks = root / "locks"
        for p in (self.datasets, self.pipelines, self.runs, self.uploads, self.locks):
            p.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: int | str) -> Path:
        return self.runs / f"{int(run_id):05d}"

    def dataset_dir(self, dataset_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(dataset_id)):
            raise ValueError(f"{dataset_id!r} is not a dataset id.")
        return self.datasets / dataset_id


def record(ws: Workspace, action: str, kind: str, id: Any, text: str) -> None:
    """Add a line to the activity log: who did what, for people and agents to follow each other's work."""
    path = ws.root / "activity.jsonl"
    with locked(ws.locks / "activity.lock"):
        if path.exists() and path.stat().st_size > 2_000_000:  # keep the newest half
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[len(lines) // 2:]) + "\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now_iso(), "by": ACTOR.get(), "action": action, "kind": kind, "id": id, "text": text}, ensure_ascii=False) + "\n")
