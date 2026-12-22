"""Run queue: one training process at a time, each in its own subprocess.

The queue lives in the workspace (queue/<run id>), so several MSMF processes can share one workspace: the canvas
and an agent platform's MCP server, for example. Whichever process holds locks/queue.lock trains; the others add
and stop runs through the same files, and one of them takes over if the holder goes away.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..store import ACTOR, FileLock, Workspace, next_number, now_iso, read_json, write_json

FINAL = {"done", "failed", "stopped", "cancelled", "interrupted"}
KILL_AFTER = 60.0  # seconds a run gets to stop by itself


log = logging.getLogger("msmf")


def usable(r: object) -> bool:
    """Whether a run.json holds what every list of runs needs."""
    return isinstance(r, dict) and {"id", "status", "config"} <= r.keys() and "template" in (r["config"].get("model") or {})


class RunManager:
    def __init__(self, ws: Workspace, python: str | None = None):
        self.ws = ws
        self.python = python or sys.executable
        self.qdir = ws.root / "queue"
        self.qdir.mkdir(parents=True, exist_ok=True)
        self.current_file = ws.root / "queue-current.json"
        self.cv = threading.Condition()
        self._closed = False
        self._cache: dict[str, tuple[int, dict]] = {}
        self._cache_lock = threading.Lock()
        self._owner = FileLock(ws.locks / "queue.lock")
        self.is_owner = self._owner.acquire(blocking=False)
        if self.is_owner:
            self._recover()
        threading.Thread(target=self._loop, daemon=True, name="run-queue").start()

    # ---------- public ----------
    @property
    def queue(self) -> list[int]:
        """Queued run ids, first to train first."""
        marks = []
        for p in self.qdir.iterdir():
            if p.name.isdigit():
                try:
                    marks.append((p.stat().st_mtime_ns, int(p.name)))
                except FileNotFoundError:
                    continue
        return [i for _, i in sorted(marks)]

    def _enqueue(self, run_id: int) -> None:
        with self.cv:
            (self.qdir / f"{run_id:05d}").touch()
            self.cv.notify_all()

    def create(self, config: dict, pipeline_id: str | None, tags: dict | None = None) -> dict:
        run_id = next_number(self.ws.root / "run_counter.json", lambda n: self.ws.run_dir(n).exists())
        rdir = self.ws.run_dir(run_id)
        (rdir / "logs").mkdir(parents=True)
        run = {"id": run_id, "number": run_id, "name": config.get("name", f"Run {run_id}"), "status": "queued", "created": now_iso(),
               "pipeline_id": pipeline_id, "dataset_id": config.get("dataset_id"), "config": config, "by": ACTOR.get(),
               "workspace": str(self.ws.root), "tags": tags or {}}
        write_json(rdir / "run.json", run)
        (rdir / "metrics.jsonl").touch()
        self._enqueue(run_id)
        return run

    def resume(self, run_id: int, config: dict) -> dict:
        """Put a finished-early run back in the queue; the worker continues from its last completed epoch."""
        rdir = self.ws.run_dir(run_id)
        (rdir / "STOP").unlink(missing_ok=True)
        r = read_json(rdir / "run.json")
        r.update(status="queued", config=config, error=None, finished=None, resume=True, resumed=int(r.get("resumed") or 0) + 1)
        write_json(rdir / "run.json", r)
        self._event(rdir, {"type": "status", "status": "queued"})
        self._enqueue(run_id)
        return r

    def _records(self) -> list[dict]:
        """Every run.json, newest first, re-read only when the file changed."""
        out = []
        for d in sorted(self.ws.runs.iterdir(), key=lambda d: d.name, reverse=True):
            p = d / "run.json"
            try:
                stamp = p.stat().st_mtime_ns
            except (FileNotFoundError, NotADirectoryError):
                continue
            notes = d / "notes.json"
            if notes.exists():
                stamp += notes.stat().st_mtime_ns
            with self._cache_lock:
                hit = self._cache.get(d.name)
            if not hit or hit[0] != stamp:
                r = read_json(p)
                if not usable(r):
                    continue
                hit = (stamp, r | (read_json(notes) or {}))
                with self._cache_lock:
                    self._cache[d.name] = hit
            out.append(hit[1])
        return out

    def list(self) -> list[dict]:
        out, queue = [], self.queue
        for r in self._records():
            model = r["config"]["model"]
            out.append({k: r.get(k) for k in ("id", "name", "status", "created", "finished", "seconds", "dataset_id", "summary",
                                              "progress", "error", "pipeline_id", "tags", "by", "resumed", "notes", "starred")}
                       | {"hidden": [h["units"] for h in model.get("hidden", [])] if model["template"] == "mlp" else [],
                          "template": model["template"], "queue_position": (queue.index(r["id"]) + 1) if r["id"] in queue else None})
        return out

    def stamp(self) -> str:
        """Changes whenever any run changes; the canvas polls it to know when to refresh."""
        newest, n = 0, 0
        for d in self.ws.runs.iterdir():
            try:
                newest = max(newest, (d / "run.json").stat().st_mtime_ns, *(p.stat().st_mtime_ns for p in d.glob("notes.json")))
                n += 1
            except (FileNotFoundError, NotADirectoryError):
                continue
        return f"{n}:{newest}"

    def wait(self, run_id: int, seconds: float) -> dict | None:
        """Return the run, waiting up to `seconds` for it to reach a final state."""
        deadline = time.time() + max(0.0, seconds)
        while True:
            r = self.get(run_id)
            if not r or r.get("status") in FINAL or time.time() >= deadline:
                return r
            time.sleep(0.5)

    def delete(self, run_id: int) -> None:
        import shutil

        r = self.get(run_id)
        if r and r.get("status") in ("queued", "running"):
            raise ValueError(f"Run {run_id} is {r['status']}. Stop it before deleting it.")
        shutil.rmtree(self.ws.run_dir(run_id), ignore_errors=True)

    def get(self, run_id: int) -> dict | None:
        return read_json(self.ws.run_dir(run_id) / "run.json")

    def stop(self, run_id: int) -> dict:
        rdir = self.ws.run_dir(run_id)
        try:
            (self.qdir / f"{run_id:05d}").unlink()  # whoever removes the marker owns the run
        except FileNotFoundError:
            r = read_json(rdir / "run.json")
            if r.get("status") in ("queued", "running"):  # a finished run has nothing to stop
                (rdir / "STOP").touch()
            return r
        r = read_json(rdir / "run.json")
        r.update(status="cancelled", finished=now_iso())
        write_json(rdir / "run.json", r)
        self._event(rdir, {"type": "status", "status": "cancelled"})
        return r

    def status(self) -> dict:
        return {"running": (read_json(self.current_file) or {}).get("run_id"), "queued": self.queue}

    def close(self) -> None:
        with self.cv:
            self._closed = True
            self.cv.notify_all()

    # ---------- internals ----------
    def _event(self, rdir: Path, ev: dict) -> None:
        ev.setdefault("t", round(time.time(), 3))
        with open(rdir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    def _recover(self) -> None:
        write_json(self.current_file, {"run_id": None})
        for d in sorted(self.ws.runs.iterdir()):
            r = read_json(d / "run.json")
            if not usable(r):
                continue
            if r["status"] == "running":
                r.update(status="interrupted", error="The server stopped while this run was training. Resume it to continue from its "
                                                     "last completed epoch.", finished=now_iso())
                write_json(d / "run.json", r)
                self._event(d, {"type": "status", "status": "interrupted", "error": r["error"]})
            elif r["status"] == "queued" and not (self.qdir / f"{r['id']:05d}").exists():
                (self.qdir / f"{r['id']:05d}").touch()

    def _next(self) -> int | None:
        for run_id in self.queue:
            try:
                (self.qdir / f"{run_id:05d}").unlink()
            except FileNotFoundError:
                continue  # cancelled a moment ago
            return run_id
        return None

    def _loop(self) -> None:
        while not self._closed:
            try:
                self._turn()
            except Exception:  # a full disk or a bad file must not end the queue for good
                log.exception("The training queue had a problem and carries on.")
                time.sleep(2.0)
        if self.is_owner:
            self._owner.release()

    def _turn(self) -> None:
        if not self.is_owner:
            self.is_owner = self._owner.acquire(blocking=False)
            if not self.is_owner:
                time.sleep(2.0)
                return
            self._recover()
        run_id = self._next()
        if run_id is None:
            with self.cv:
                if not self._closed and not self.queue:
                    self.cv.wait(timeout=1.0)  # another process may have queued a run
            return
        try:
            self._train(run_id)
        except Exception as e:  # noqa: BLE001 - one broken run must not stop the queue
            rdir = self.ws.run_dir(run_id)
            r = read_json(rdir / "run.json")
            if r:
                r.update(status="failed", finished=now_iso(), error=f"Could not start training: {type(e).__name__}: {e}")
                write_json(rdir / "run.json", r)
        finally:
            write_json(self.current_file, {"run_id": None})

    def _train(self, run_id: int) -> None:
        rdir = self.ws.run_dir(run_id)
        write_json(self.current_file, {"run_id": run_id})
        attempt = (read_json(rdir / "run.json") or {}).get("resumed")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with open(rdir / "logs" / "train.log", "a", encoding="utf-8") as log:
            proc = subprocess.Popen([self.python, "-u", "-m", "msmf.train.worker", "--run", str(rdir)],
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            asked = None
            while True:
                try:
                    code = proc.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    if asked is None and (rdir / "STOP").exists():
                        asked = time.time()
                    # Evaluating the best checkpoint after a stop is allowed to finish; only a stuck trainer is killed.
                    if asked and time.time() - asked > KILL_AFTER and (read_json(rdir / "run.json") or {}).get("phase") != "evaluating":
                        proc.kill()
        r = read_json(rdir / "run.json")
        # A run resumed while its process was still closing is queued again; that is not this attempt's failure.
        if r and r.get("status") not in FINAL and r.get("resumed") == attempt:
            tail = (rdir / "logs" / "train.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            stopped = (rdir / "STOP").exists()
            r.update(status="stopped" if stopped else "failed", finished=now_iso(),
                     error=None if stopped else f"The training process exited with code {code}.\n{tail}")
            write_json(rdir / "run.json", r)
            self._event(rdir, {"type": "status", "status": r["status"], "error": r.get("error")})
