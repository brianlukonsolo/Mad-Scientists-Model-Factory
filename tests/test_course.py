"""The Learn course: every lesson is complete, every symbol explains itself, and guided steps point at controls that exist."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_shared import mcp

from msmf import course
from msmf.api.app import create_app
from msmf.course import DEMOS, DO, GO, practice
from msmf.course.maths import parse_math
from msmf.models.spec import PipelineConfig

WEB = Path(__file__).resolve().parents[1] / "web" / "src"
LESSONS = course.load()[1]


def blocks(kind: str):
    return [(x["id"], b) for x in LESSONS.values() for b in x["blocks"] if b["type"] == kind]


def test_every_lesson_is_complete():
    assert len(LESSONS) >= 40
    for x in LESSONS.values():
        kinds = [b["type"] for b in x["blocks"]]
        assert kinds.count("quiz") == 1 and kinds.count("key") == 1, x["id"]
        assert x["summary"] and x["minutes"] > 0
        assert not any(":::" in b.get("text", "") for b in x["blocks"]), x["id"]
    for id, q in blocks("quiz"):
        assert len(q["options"]) == 3 and q["question"] and q["why"], id
    assert {b["demo"] for _, b in blocks("demo")} == set(DEMOS)


def test_every_symbol_is_explained_and_every_equation_has_a_plain_version():
    assert [m for x in LESSONS.values() for m in x["missing"]] == []
    for id, e in blocks("eq"):
        assert e["plain"] and e["words"] and e["example"], (id, e["name"])


def test_an_unexplained_symbol_is_noticed():
    assert parse_math("q + 1", {})[2] == ["q"]
    with pytest.raises(ValueError, match="Unknown symbol"):
        parse_math(r"\nonsense", {})


def test_guided_steps_name_real_places():
    source = "\n".join(p.read_text(encoding="utf-8") for p in WEB.rglob("*.tsx") if "learn" not in p.parts) + (WEB / "store.ts").read_text(encoding="utf-8")
    known = PipelineConfig().model_dump()
    for id, b in blocks("try"):
        for s in b["steps"]:
            assert s["go"] or s["at"], (id, s)
            assert not s["go"] or GO.match(s["go"]), (id, s)
            assert not s["do"] or DO.match(s["do"]) and s["at"], (id, s)
            assert not s["wait"] or s["do"] == "press", (id, s)
            if (s["do"] or "").startswith("set:"):
                group, key = re.match(r"set:(\w+)\.(\w+)", s["do"]).groups()
                assert key in known[group], (id, s)
            for words in filter(None, (s["at"], (s["wait"] or "").removeprefix("!"))):
                # Numbers, columns and labels on the screen depend on the pipeline.
                words = re.sub(r"^(Layer|Gate|Golden) \d |^(Role of|Label of|Compare run)\b.*|(?<=^By) channel$|\b\d (times|trials)$", "", words)
                assert words in source, (id, words)


def test_every_step_starts_from_settings_that_are_valid():
    for id, b in blocks("try"):
        for i, s in enumerate(b["steps"]):
            PipelineConfig(**practice.state(LESSONS[id], i))
            if (s["do"] or "").startswith("set:"):  # a step must change something, or there is nothing to do
                path, _, want = s["do"][4:].partition("=")
                got = PipelineConfig(**practice.state(LESSONS[id], i)).model_dump()
                for k in path.split("."):
                    got = got[int(k)] if isinstance(got, list) else got[k]
                assert str(got).lower() != want.lower(), (id, s)


def test_people_and_agents_read_the_same_course(fx):
    with TestClient(create_app(fx.settings, fx), raise_server_exceptions=False) as c:
        assert c.get("/api/course").json() == mcp(c, "msmf_course")
        assert c.get("/api/course/neuron").json()["title"] == "One neuron: a weighted sum"
        assert "Lessons:" in c.get("/api/course/nope").json()["detail"]
        assert "bias" in mcp(c, "msmf_course", {"lesson": "neuron"})["text"]


def test_practice_project_is_made_once(fx):
    a, b = fx.start_practice(), fx.start_practice()
    assert a["created"] and not b["created"] and a["id"] == b["id"]
    cfg = fx.get_pipeline(a["id"])["config"]
    assert cfg["fields"]["inputs"] == ["text"] and cfg["fields"]["target"] == "label" and cfg["fields"]["slice"] == "channel"
    rows = practice.rows()
    assert rows == practice.rows()
    assert b == a | {"created": False}
    assert not {r["text"] for r in rows["train"]} & {r["text"] for r in rows["test"]}


def test_a_lesson_puts_the_practice_project_into_its_starting_state(fx):
    pid = fx.start_practice()["id"]
    fx.update_pipeline(pid, {"train": {"epochs": 99}, "model": {"template": "textcnn"}})
    with TestClient(create_app(fx.settings, fx), raise_server_exceptions=False) as c:
        r = c.post("/api/course/practice?lesson=first-model").json()
        assert r["id"] == pid and r["run"] is None
        cfg = fx.get_pipeline(pid)["config"]
        assert (cfg["model"]["template"], cfg["train"]["lr"], cfg["train"]["epochs"]) == ("linear", 0.001, 15)
        assert mcp(c, "msmf_start_practice", {"lesson": "first-model", "step": 1})["id"] == pid
        assert fx.get_pipeline(pid)["config"]["train"]["lr"] == 0.01
        fx.start_practice("guarding-quality", 5)
        ev = fx.get_pipeline(pid)["config"]["evaluate"]
        assert ev["gates"][0]["value"] == 0.7 and ev["golden"][0] == {"input": "I want my money back", "expected": "refund", "note": "", "tolerance": 0}
        assert c.post("/api/course/practice?lesson=nope").status_code == 400
    assert any(ch["to"] == 99 for h in fx.pipeline_history(pid) for ch in h["changes"])  # nothing the person tried is lost


def test_the_practice_project_mends_itself(fx):
    a = fx.start_practice()
    for f in (fx.ws.dataset_dir(a["dataset_id"]) / "cache").glob("train*"):
        f.write_bytes(b"not parquet")
    b = fx.start_practice("first-model")
    assert b["id"] == a["id"] and len(fx.datasets.load(b["dataset_id"], "train")) == 1200
    shutil.rmtree(fx.ws.dataset_dir(b["dataset_id"]))
    c = fx.start_practice()
    assert fx.get_pipeline(c["id"])["config"]["dataset_id"] == c["dataset_id"] and fx._loads(c["dataset_id"])
    fx.delete_pipeline(a["id"])
    assert fx.start_practice()["created"]
