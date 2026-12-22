"""Small helpers for the file-based store: atomic JSON, ids and folder layout."""

from __future__ import annotations

import contextlib
import contextvars
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no flock; MSMF runs in Linux containers
    fcntl = None

_lock = threading.Lock()
log = logging.getLogger("msmf")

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
    """The contents of a JSON file. A damaged file is moved aside and replaced by its spare copy, or by `default`, so that one
    bad file never stops everything that reads a list of them."""
    for last in (False, True):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except ValueError:  # not JSON, or not text
            if not last:
                time.sleep(0.05)
    try:
        spare = json.loads(_spare(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        spare = None
    kept = set_aside(path)
    log.warning("%s was damaged. It is kept as %s%s.", path, kept, " and its spare copy took over" if spare is not None else "")
    if spare is None:
        return default
    write_json(path, spare)
    return spare


# These cannot be worked out again from anything else, so a spare copy is written beside them.
SPARED = {"manifest.json", "run.json", "releases.json", "settings.json"}


def _spare(path: Path) -> Path:
    return path.with_name(f".{path.name}.bak")


def damaged_copies(path: Path) -> list[Path]:
    return sorted(path.parent.glob(f"{path.name}.damaged-*"))


def set_aside(path: Path, folder: Path | None = None) -> Path | None:
    """Move a damaged file or folder out of the way without deleting it."""
    to = (folder or path.parent) / f"{path.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1000000}"
    try:
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, to)
    except OSError:  # someone else moved it first, or the folder is read only
        return None
    return to


def write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2, default=_json_default)
    _put(path, text)
    if path.name in SPARED:
        _put(_spare(path), text)


def _put(path: Path, text: str) -> None:
    """Write a file in one step: after a power cut, it holds the old text or the new text and never half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(20):
            try:
                tmp.replace(path)
                return
            except PermissionError:  # Windows: a reader holds the file open for a moment
                time.sleep(0.05 * (attempt + 1))
        tmp.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def explain(e: Exception) -> str:
    """An unexpected error in words that say what to do about it."""
    if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):
        return "The disk is full, so nothing was saved. Free some space, for example by deleting old runs or backups, and try again."
    if isinstance(e, PermissionError):
        return f"MSMF may not write to {e.filename}. Check the permissions of that folder."
    if isinstance(e, MemoryError):
        return "The computer ran out of memory. Close other programs or use less data, and try again."
    return f"Something went wrong inside MSMF ({type(e).__name__}: {e}). Your saved work is safe. Try again; the server log has the details."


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


def next_number(counter_file: Path, taken: Callable[[int], bool] = lambda n: False) -> int:
    """Increment and return a counter stored in a file (run numbers). `taken` skips numbers in use, in case the counter was lost."""
    with _lock, locked(counter_file.with_suffix(".lock")):
        n = read_json(counter_file, 0)
        n = (n if isinstance(n, int) else 0) + 1
        while taken(n):
            n += 1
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
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            path.write_text("\n".join(lines[len(lines) // 2:]) + "\n", encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now_iso(), "by": ACTOR.get(), "action": action, "kind": kind, "id": id, "text": text}, ensure_ascii=False) + "\n")
