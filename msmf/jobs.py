"""Background jobs: anything that takes longer than a quick API call (downloads, data generation, exports, sweeps).

Each job is a JSON file in workspace/jobs. A job either runs a Python function in a worker thread, or a
subprocess (python -m msmf.tasks <job folder>) for work that needs PyTorch, so the API process never holds the GPU.
Agents start a job, get its id at once, and poll msmf_get_job until it finishes.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .store import ACTOR, FileLock, Workspace, next_number, now_iso, read_json, write_json

JOB_FINAL = {"done", "failed", "cancelled", "interrupted"}


class Cancelled(Exception):
    pass


class JobContext:
    """Handed to a job function: report progress, check for cancellation, write notes."""

    def __init__(self, manager: JobManager, job_id: str):
        self.manager, self.id = manager, job_id
        self.cancel_event = threading.Event()
        self.dir = manager.job_dir(job_id)

    @property
    def cancelled(self) -> bool:
        """Cancelled here, or by another MSMF process sharing the workspace."""
        return self.cancel_event.is_set() or (self.dir / "CANCEL").exists()

    def progress(self, done: float, total: float | None = None, text: str | None = None) -> None:
        self.check()
        p = {"done": done, "total": total}
        if text:
            p["text"] = text
        self.manager._update(self.id, progress=p)

    def note(self, text: str) -> None:
        job = self.manager.get(self.id) or {}
        notes = (job.get("notes") or [])[-49:] + [text]
        self.manager._update(self.id, notes=notes)

    def check(self) -> None:
        if self.cancelled:
            raise Cancelled()


class JobManager:
    def __init__(self, ws: Workspace, threads: int = 6):
        self.ws = ws
        self.root = ws.root / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="msmf-job")
        self.contexts: dict[str, JobContext] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.cv = threading.Condition()
        # Another MSMF process on the same workspace can tell from this lock that our jobs are alive.
        self.instance = uuid.uuid4().hex[:12]
        self._alive = FileLock(ws.locks / f"instance-{self.instance}.lock")
        self._alive.acquire()
        self._recover()

    # ---------- paths and records ----------
    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def get(self, job_id: str) -> dict | None:
        if not re.fullmatch(r"job-\d+", str(job_id)):
            return None
        return read_json(self.job_dir(job_id) / "job.json")

    def _update(self, job_id: str, **changes) -> dict:
        with self.cv:
            job = self.get(job_id) or {}
            job.update(changes)
            write_json(self.job_dir(job_id) / "job.json", job)
            self.cv.notify_all()
            return job

    def _recover(self) -> None:
        dead: dict[str | None, bool] = {None: True}
        for d in self.root.iterdir():
            job = read_json(d / "job.json") if d.is_dir() else None
            if isinstance(job, dict) and job.get("status") not in JOB_FINAL:
                owner = job.get("instance")
                if owner not in dead:
                    lock = FileLock(self.ws.locks / f"instance-{owner}.lock")
                    dead[owner] = lock.acquire(blocking=False)
                    lock.release()
                if not dead[owner]:
                    continue
                job.update(status="interrupted", error="MSMF restarted while this job was running. Start it again.", finished=now_iso())
                write_json(d / "job.json", job)

    def _new(self, kind: str, params: dict, title: str) -> dict:
        n = next_number(self.root / "counter.json", lambda n: self.job_dir(f"job-{n:05d}").exists())
        job_id = f"job-{n:05d}"
        self.job_dir(job_id).mkdir(parents=True, exist_ok=True)
        job = {"id": job_id, "kind": kind, "title": title, "status": "queued", "created": now_iso(), "params": params,
               "by": ACTOR.get(), "instance": self.instance, "progress": None, "result": None, "error": None, "notes": []}
        write_json(self.job_dir(job_id) / "job.json", job)
        return job

    # ---------- starting jobs ----------
    def submit(self, kind: str, params: dict, fn: Callable[[JobContext], Any], title: str = "") -> dict:
        """Run fn(ctx) in a worker thread. Its return value becomes job.result."""
        job = self._new(kind, params, title or kind)
        ctx = JobContext(self, job["id"])
        self.contexts[job["id"]] = ctx

        def wrapped():
            ACTOR.set(job["by"])
            if ctx.cancelled:
                return
            self._update(job["id"], status="running", started=now_iso())
            t0 = time.time()
            try:
                result = fn(ctx)
                self._update(job["id"], status="done", result=result, finished=now_iso(), seconds=round(time.time() - t0, 1))
            except Cancelled:
                self._update(job["id"], status="cancelled", finished=now_iso(), seconds=round(time.time() - t0, 1))
            except Exception as e:  # noqa: BLE001 - every failure must reach the caller
                msg = str(e) if e.__class__.__name__ in ("DataError", "ValueError", "JobError") else f"{type(e).__name__}: {e}"
                (self.job_dir(job["id"]) / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                self._update(job["id"], status="failed", error=msg, finished=now_iso(), seconds=round(time.time() - t0, 1))
            finally:
                self.contexts.pop(job["id"], None)

        self.pool.submit(wrapped)
        return job

    def submit_process(self, kind: str, params: dict, title: str = "", timeout: float = 6 * 3600) -> dict:
        """Run python -m msmf.tasks <job folder> in its own process (for PyTorch work)."""
        job = self._new(kind, params, title or kind)
        job_id = job["id"]

        def runner(ctx: JobContext):
            log = open(self.job_dir(job_id) / "log.txt", "a", encoding="utf-8")  # noqa: SIM115 - the child writes to it; closed in finally
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.Popen([sys.executable, "-u", "-m", "msmf.tasks", str(self.job_dir(job_id))],
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            self.procs[job_id] = proc
            t0 = time.time()
            try:
                while proc.poll() is None:
                    if ctx.cancelled or time.time() - t0 > timeout:
                        proc.kill()
                        proc.wait()
                        if ctx.cancelled:
                            raise Cancelled()
                        raise JobError(f"The job ran longer than {timeout / 60:.0f} minutes and was stopped.")
                    time.sleep(0.3)
            finally:
                log.close()
                self.procs.pop(job_id, None)
            out = read_json(self.job_dir(job_id) / "result.json")
            if proc.returncode != 0 or out is None or out.get("error"):
                err = (out or {}).get("error")
                if not err:
                    tail = (self.job_dir(job_id) / "log.txt").read_text(encoding="utf-8", errors="replace")[-1200:]
                    err = f"The job process exited with code {proc.returncode}. {tail}"
                raise JobError(err)
            return out.get("result")

        # The subprocess reads its params from job.json; progress it writes there too.
        return self._submit_existing(job, runner)

    def _submit_existing(self, job: dict, fn: Callable[[JobContext], Any]) -> dict:
        ctx = JobContext(self, job["id"])
        self.contexts[job["id"]] = ctx

        def wrapped():
            ACTOR.set(job["by"])
            if ctx.cancelled:
                return
            self._update(job["id"], status="running", started=now_iso())
            t0 = time.time()
            try:
                result = fn(ctx)
                self._update(job["id"], status="done", result=result, finished=now_iso(), seconds=round(time.time() - t0, 1))
            except Cancelled:
                self._update(job["id"], status="cancelled", finished=now_iso(), seconds=round(time.time() - t0, 1))
            except Exception as e:  # noqa: BLE001
                (self.job_dir(job["id"]) / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                self._update(job["id"], status="failed", error=str(e), finished=now_iso(), seconds=round(time.time() - t0, 1))
            finally:
                self.contexts.pop(job["id"], None)

        self.pool.submit(wrapped)
        return job

    # ---------- reading and control ----------
    def wait(self, job_id: str, seconds: float) -> dict | None:
        """Return the job, waiting up to `seconds` for it to finish."""
        deadline = time.time() + max(0.0, seconds)
        with self.cv:
            while True:
                job = self.get(job_id)
                if not job or job["status"] in JOB_FINAL:
                    return job
                left = deadline - time.time()
                if left <= 0:
                    return job
                self.cv.wait(timeout=min(left, 0.5))

    def list(self, limit: int = 50, kind: str | None = None) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            job = read_json(d / "job.json")
            if isinstance(job, dict) and "kind" in job and (not kind or job["kind"] == kind):
                out.append({k: job.get(k) for k in ("id", "kind", "title", "status", "created", "finished", "seconds", "progress", "error", "by")}
                           | {"has_result": job.get("result") is not None})
            if len(out) >= limit:
                break
        return out

    def cancel(self, job_id: str) -> dict | None:
        if not self.get(job_id):
            return None
        (self.job_dir(job_id) / "CANCEL").touch()
        ctx = self.contexts.get(job_id)
        if ctx:
            ctx.cancel_event.set()
        proc = self.procs.get(job_id)
        if proc and proc.poll() is None:
            proc.kill()
        job = self.get(job_id)
        if job and job["status"] == "queued":
            job = self._update(job_id, status="cancelled", finished=now_iso())
        return job

    def close(self) -> None:
        self._alive.release()
        self._alive.path.unlink(missing_ok=True)

    def running(self) -> list[str]:
        return [j["id"] for j in self.list(200) if j["status"] in ("queued", "running")]


class JobError(RuntimeError):
    pass


def task_progress(job_dir: Path, done: float, total: float | None = None, text: str | None = None) -> None:
    """Used by subprocess tasks to report progress into job.json."""
    job = read_json(job_dir / "job.json", {})
    job["progress"] = {"done": done, "total": total, **({"text": text} if text else {})}
    write_json(job_dir / "job.json", job)


def task_result(job_dir: Path, result: Any = None, error: str | None = None) -> None:
    write_json(job_dir / "result.json", {"result": result, "error": error})


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
