"""Predictions from trained runs, served by one long-lived helper process.

The API process never imports PyTorch. The helper (python -m msmf.serve.predictor) keeps up to four
models loaded on the CPU and answers JSON requests, one line in and one line out.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

MAX_LOADED = 4


class PredictorClient:
    def __init__(self, timeout: float = 120.0):
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.timeout = timeout

    def _start(self) -> None:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "msmf.serve.predictor"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, creationflags=flags)

    def call(self, req: dict) -> dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            assert self.proc and self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            result: list[str] = []
            t = threading.Thread(target=lambda: result.append(self.proc.stdout.readline()), daemon=True)
            t.start()
            t.join(self.timeout)
            if not result or not result[0]:
                self.close()
                raise TimeoutError("The predictor did not answer in time. It has been restarted; try again.")
            out = json.loads(result[0])
            if out.get("error"):
                raise ValueError(out["error"])
            return out

    def forget(self, run_dir: str) -> None:
        if self.proc and self.proc.poll() is None:
            with contextlib.suppress(Exception):  # a dead predictor has nothing to forget
                self.call({"op": "forget", "run_dir": run_dir})

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        self.proc = None


def main() -> None:
    from ..models.adapters import LoadedModel

    models: OrderedDict[str, tuple[float, LoadedModel]] = OrderedDict()

    def get(run_dir: str) -> LoadedModel:
        p = Path(run_dir)
        stamp = (p / "checkpoints" / "best.safetensors").stat().st_mtime if (p / "checkpoints" / "best.safetensors").exists() else 0
        hit = models.get(run_dir)
        if hit and hit[0] == stamp:
            models.move_to_end(run_dir)
            return hit[1]
        m = LoadedModel(p, device="cpu")
        models[run_dir] = (stamp, m)
        while len(models) > MAX_LOADED:
            models.popitem(last=False)
        return m

    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get("op") == "forget":
                models.pop(req["run_dir"], None)
                out = {"ok": True}
            else:
                t0 = time.perf_counter()
                m = get(req["run_dir"])
                load_ms = (time.perf_counter() - t0) * 1000
                t1 = time.perf_counter()
                preds = m.predict(req["inputs"], top_k=int(req.get("top_k", 3)), threshold=req.get("threshold"))
                out = {"predictions": preds, "ms": round((time.perf_counter() - t1) * 1000, 2), "load_ms": round(load_ms, 1),
                       "task": m.task, "threshold": m.threshold}
        except Exception as e:  # noqa: BLE001 - errors go back to the caller
            out = {"error": f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)}
        sys.stdout.write(json.dumps(out, default=float) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
