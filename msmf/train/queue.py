"""Run queue: one training process at a time, each in its own subprocess."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from ..store import Workspace, next_number, now_iso, read_json, write_json

FINAL = {"done", "failed", "stopped", "cancelled", "interrupted"}


class RunManager:
    def __init__(self, ws: Workspace, python: str | None = None):
        self.ws = ws
        self.python = python or sys.executable
        self.queue: deque[int] = deque()
        self.current: tuple[int, subprocess.Popen] | None = None
        self.cv = threading.Condition()
        self._recover()
        threading.Thread(target=self._loop, daemon=True, name="run-queue").start()

    # ---------- public ----------
    def create(self, config: dict, pipeline_id: str | None, tags: dict | None = None) -> dict:
        run_id = next_number(self.ws.root / "run_counter.json")
        rdir = self.ws.run_dir(run_id)
        (rdir / "logs").mkdir(parents=True)
        run = {"id": run_id, "number": run_id, "name": config.get("name", f"Run {run_id}"), "status": "queued", "created": now_iso(),
               "pipeline_id": pipeline_id, "dataset_id": config.get("dataset_id"), "config": config,
               "workspace": str(self.ws.root), "tags": tags or {}}
        write_json(rdir / "run.json", run)
        (rdir / "metrics.jsonl").touch()
        with self.cv:
            self.queue.append(run_id)
            self.cv.notify()
        return run

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.ws.runs.iterdir(), key=lambda d: d.name, reverse=True):
            r = read_json(d / "run.json")
            if r:
                model = r["config"]["model"]
                out.append({k: r.get(k) for k in ("id", "name", "status", "created", "finished", "seconds", "dataset_id", "summary",
                                                    "progress", "error", "pipeline_id", "tags")}
                           | {"hidden": [h["units"] for h in model.get("hidden", [])] if model["template"] == "mlp" else [],
                              "template": model["template"],
                              "queue_position": (list(self.queue).index(r["id"]) + 1) if r["id"] in self.queue else None})
        return out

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
        with self.cv:
            if run_id in self.queue:
                self.queue.remove(run_id)
                r = read_json(rdir / "run.json")
                r.update(status="cancelled", finished=now_iso())
                write_json(rdir / "run.json", r)
                self._event(rdir, {"type": "status", "status": "cancelled"})
                return r
        (rdir / "STOP").touch()
        if self.current and self.current[0] == run_id:
            proc = self.current[1]
            threading.Thread(target=self._kill_later, args=(proc, 60), daemon=True).start()
        return read_json(rdir / "run.json")

    def status(self) -> dict:
        return {"running": self.current[0] if self.current else None, "queued": list(self.queue)}

    # ---------- internals ----------
    def _event(self, rdir: Path, ev: dict) -> None:
        import json

        ev.setdefault("t", round(time.time(), 3))
        with open(rdir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    def _recover(self) -> None:
        for d in sorted(self.ws.runs.iterdir()):
            r = read_json(d / "run.json")
            if not r:
                continue
            if r["status"] == "running":
                r.update(status="interrupted", error="The server stopped while this run was training.", finished=now_iso())
                write_json(d / "run.json", r)
                self._event(d, {"type": "status", "status": "interrupted", "error": r["error"]})
            elif r["status"] == "queued":
                self.queue.append(r["id"])

    def _kill_later(self, proc: subprocess.Popen, seconds: float) -> None:
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _loop(self) -> None:
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                run_id = self.queue.popleft()
            rdir = self.ws.run_dir(run_id)
            log = open(rdir / "logs" / "train.log", "a", encoding="utf-8")  # noqa: SIM115 - the worker writes to it; closed after wait()
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.Popen([self.python, "-u", "-m", "msmf.train.worker", "--run", str(rdir)],
                                    stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            self.current = (run_id, proc)
            code = proc.wait()
            log.close()
            self.current = None
            r = read_json(rdir / "run.json")
            if r and r.get("status") not in FINAL:
                tail = (rdir / "logs" / "train.log").read_text(encoding="utf-8", errors="replace")[-1500:]
                stopped = (rdir / "STOP").exists()
                r.update(status="stopped" if stopped else "failed", finished=now_iso(),
                         error=None if stopped else f"The training process exited with code {code}.\n{tail}")
                write_json(rdir / "run.json", r)
                self._event(rdir, {"type": "status", "status": r["status"], "error": r.get("error")})
