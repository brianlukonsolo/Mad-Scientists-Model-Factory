"""The Learn course: every lesson is complete, every symbol explains itself, and guided steps point at controls that exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_shared import mcp

from msmf import course
from msmf.api.app import create_app
from msmf.course import CHECK, DEMOS, NODES, TABS, practice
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
            if s["go"]:
                kind, name = s["go"].split(":")
                assert name in {"node": NODES, "tab": TABS}[kind], (id, s)
            if s["check"]:
                assert CHECK.match(s["check"]), (id, s)
                if s["check"].startswith("cfg:"):
                    group, key = re.match(r"cfg:(\w+)\.(\w+)", s["check"]).groups()
                    assert key in known[group], (id, s)
            if s["at"]:
                at = re.sub(r"^Layer 1 |(?<=^By) channel$", "", s["at"])  # these depend on the pipeline
                assert at in source, (id, s["at"])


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
    assert not {r["text"] for r in rows["train"]} & {r["text"] for r in rows["test"]}
