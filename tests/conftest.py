"""Fixtures shared by the newer test files."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pytest

from msmf.config import load_settings
from msmf.service import Factory

WORDS = {"billing": "invoice refund charge payment card", "tech": "error crash login bug install", "sales": "price quote demo plan upgrade"}


def text_rows(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        label = rng.choice(list(WORDS))
        words = WORDS[label].split() + ["hello", "please", "thanks", "today"]
        out.append({"text": f"{' '.join(rng.choice(words) for _ in range(7))} {seed}x{i}", "label": label, "size": round(rng.random() * 10, 2)})
    return out


def wait_job(f: Factory, job_id: str, timeout: float = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = f.get_job(job_id, wait_seconds=5)
        if j["status"] in ("done", "failed", "cancelled", "interrupted"):
            return j
    raise AssertionError(f"job {job_id} did not finish")


def wait_run(f: Factory, run_id: int, timeout: float = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = f.get_run(run_id, wait_seconds=5)
        if r["status"] in ("done", "failed", "stopped", "cancelled", "interrupted"):
            return r
    raise AssertionError(f"run {run_id} did not finish")


def make_factory(ws: Path, *roots: Path) -> Factory:
    s = load_settings(ws)
    s.allowed_roots = [str(r) for r in roots]
    s.save()
    return Factory(s)


@pytest.fixture()
def fx(tmp_path: Path, monkeypatch):
    """A factory with one registered dataset, `fx.ds`."""
    monkeypatch.setenv("MSMF_MCP_ALLOWED_HOSTS", "testserver,localhost:*,127.0.0.1:*")
    d = tmp_path / "data"
    d.mkdir()
    for name, n, seed in (("train", 300, 1), ("dev", 60, 2), ("test", 80, 3)):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in text_rows(n, seed)), encoding="utf-8")
    f = make_factory(tmp_path / "ws", d)
    f.ds = f.link_dataset(str(d), "support")["id"]
    yield f
    f.close()
