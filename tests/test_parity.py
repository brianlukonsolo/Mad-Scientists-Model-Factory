"""People and agents can do the same things: every MCP tool has a REST route that the canvas uses, and the other way round."""

from __future__ import annotations

import re
from pathlib import Path

import anyio
import pytest

from msmf.api.app import create_app
from msmf.capabilities import ONE_SIDED, PAIRS
from msmf.docs.guide import TOPICS
from msmf.mcp_server import build_mcp

WEB = Path(__file__).resolve().parents[1] / "web" / "src"


@pytest.fixture()
def tools(fx) -> dict:
    return {t.name: t for t in anyio.run(build_mcp(fx).list_tools)}


@pytest.fixture()
def routes(fx) -> set[str]:
    out = set()
    for r in create_app(fx.settings, fx).routes:
        if getattr(r, "path", "").startswith("/api/"):
            out |= {f"{m} {r.path.replace(':path}', '}')}" for m in r.methods - {"HEAD"}}
    return out


def test_every_tool_and_route_is_paired_or_explained(tools, routes):
    paired_tools = {t for a, _ in PAIRS.values() for t in a}
    paired_routes = {r for _, b in PAIRS.values() for r in b}
    assert set(tools) == paired_tools, "a tool is missing from capabilities.py, or a listed tool does not exist"
    assert routes == paired_routes | set(ONE_SIDED), "a route is missing from capabilities.py, or a listed route does not exist"
    assert not paired_routes & set(ONE_SIDED)
    assert all(a and b for a, b in PAIRS.values()), "a capability needs both an MCP tool and a REST route"


def client_url(body: str) -> str | None:
    """The first /api URL in a client function, with every ${...} as * and no query. Templates may nest."""
    start = re.search(r"[`\"]/api/", body)
    if not start:
        return None
    quote, out, i = body[start.start()], "", start.start() + 1
    while i < len(body) and body[i] != quote:
        if body.startswith("${", i):
            depth, i, first = 1, i + 2, i + 2
            while depth:
                depth += {"{": 1, "}": -1}.get(body[i], 0)
                i += 1
            out += "" if re.search(r"[`\"]\?", body[first:i]) else "*"  # an optional query string is not part of the path
        else:
            out += body[i]
            i += 1
    return out.split("?")[0]


def test_the_canvas_calls_every_paired_route():
    if not WEB.is_dir():
        pytest.skip("the front-end source is not here")
    api = (WEB / "api.ts").read_text(encoding="utf-8")
    rest = "\n".join(p.read_text(encoding="utf-8") for p in WEB.rglob("*.ts*") if p.name != "api.ts")
    calls = {}  # "METHOD /api/x/*" -> client function names
    for name, body in re.findall(r"^  (\w+): (.*?)(?=^  \w+: |^};)", api, flags=re.DOTALL | re.MULTILINE):
        path = client_url(body)
        if not path:
            continue
        method = re.search(r"\"(POST|PUT|DELETE)\"", body)
        calls.setdefault(f"{method.group(1) if method else 'GET'} {path}", []).append(name)
    want = {r: re.sub(r"\{\w+\}", "*", r) for _, b in PAIRS.values() for r in b}
    missing = [r for r, key in want.items() if key not in calls]
    assert not missing, f"api.ts does not call: {missing}"
    unused = [r for r, key in want.items() if not any(re.search(rf"\bapi\.{n}\b", rest) for n in calls[key])]
    assert not unused, f"no part of the canvas uses: {unused}"


def test_guide_topics_and_tool_docs_match(tools):
    listed = tools["msmf_guide"].input_schema["properties"]["topic"]["anyOf"][0]["enum"]
    assert set(listed) == set(TOPICS)
    named = set(re.findall(r"msmf_[a-z_]+", " ".join(TOPICS.values())))
    assert named <= set(tools), f"the guide names tools that do not exist: {named - set(tools)}"
    assert all(t.description and t.annotations for t in tools.values())
