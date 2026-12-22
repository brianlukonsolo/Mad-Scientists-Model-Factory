"""The machine learning course: lessons in lessons/*.md, read by people on the Learn page and by agents with msmf_course.

A lesson starts with `# id | Title | minutes` and a one-line summary. Its body is Markdown with $inline maths$ and blocks:

    :::eq       name, math, plain, words, example, symbols   an equation in symbols, plain algebra and words
    :::try      guided steps: - [go=node:trainer; at=Learning rate; check=cfg:train.lr>=0.01] What to do
    :::quiz     Q: question, - wrong, + right, A: explanation
    :::demo     neuron | caption                              an interactive diagram
    :::key      the idea to take away

Each part file starts with `@part id | Title | colour | summary`.
"""

from __future__ import annotations

import functools
import re
import zlib
from pathlib import Path

from .maths import parse_math, symbol_line

FOLDER = Path(__file__).parent / "lessons"
DEMOS = ("neuron", "descent", "softmax", "activation", "size", "overfit", "threshold", "embedding", "convolution", "attention", "schedule",
         "quantise", "clusters")
NODES = ("data", "fields", "split", "features", "layers", "output", "trainer", "evaluator", "export")
TABS = ("data", "training", "evaluation", "errors", "runs", "releases", "card", "jobs", "activity", "workspace")
CHECK = re.compile(rf"(run|node:({'|'.join(NODES)})|tab:({'|'.join(TABS)})|cfg:[a-z_.0-9]+(=|>=|<=)[\w.\-]+)$")


def _fields(lines: list[str]) -> dict[str, str]:
    """`key: value` lines; an indented line continues the value above."""
    out: dict[str, str] = {}
    key = ""
    for line in lines:
        m = re.match(r"([a-z]+):\s*(.*)$", line)
        if m:
            key = m[1]
            out[key] = m[2]
        elif key and line.strip():
            out[key] = (out[key] + "\n" + line.strip()).strip()
    return out


def _equation(lines: list[str]) -> dict:
    f = _fields(lines)
    symbols = dict(symbol_line(s) for s in f.get("symbols", "").splitlines())
    tree, used, missing = parse_math(f["math"], symbols)
    return {"type": "eq", "own": symbols, "name": f["name"], "math": tree, "source": f["math"], "plain": f["plain"], "words": f["words"], "example": f.get("example", ""),
            "symbols": used, "missing": missing}


def _steps(lines: list[str]) -> dict:
    steps = []
    for line in lines:
        m = re.match(r"-\s*(?:\[([^\]]*)\]\s*)?(.+)$", line)
        if m:
            opts = dict(p.strip().split("=", 1) for p in (m[1] or "").split(";") if p.strip())
            steps.append({"text": m[2], "go": opts.get("go"), "at": opts.get("at"), "check": opts.get("check")})
        elif line.strip():
            steps[-1]["text"] += " " + line.strip()
    return {"type": "try", "steps": steps}


def _quiz(lines: list[str]) -> dict:
    out = {"type": "quiz", "question": "", "options": [], "answer": 0, "why": ""}
    for line in lines:
        if line.startswith("Q:"):
            out["question"] = line[2:].strip()
        elif line.startswith("A:"):
            out["why"] = line[2:].strip()
        elif line[:2] in ("- ", "+ "):
            if line[0] == "+":
                out["answer"] = len(out["options"])
            out["options"].append(line[2:].strip())
    # Move the options round by an amount that depends on the question, so that the right answer has no favourite place.
    by = (zlib.crc32(out["question"].encode()) >> 7) % len(out["options"])
    out["options"] = out["options"][by:] + out["options"][:by]
    out["answer"] = (out["answer"] - by) % len(out["options"])
    return out


def _lesson(text: str, part: dict) -> dict:
    lines = text.splitlines()
    id, title, minutes = (x.strip() for x in lines[0][2:].split("|"))
    body = "\n".join(lines[1:]).strip()
    summary, _, body = body.partition("\n")
    blocks: list[dict] = []
    buf: list[str] = []

    def flush() -> None:
        if md := "\n".join(buf).strip():
            blocks.append({"type": "text", "text": md})
        buf.clear()

    it = iter(body.splitlines())
    for line in it:
        m = re.match(r":::(\w+)\s*(.*)$", line)
        if not m:
            buf.append(line)
            continue
        flush()
        kind, rest = m[1], m[2]
        if kind == "demo":
            name, _, caption = rest.partition("|")
            blocks.append({"type": "demo", "demo": name.strip(), "caption": caption.strip()})
            continue
        inner = []
        for x in it:
            if x.strip() == ":::":
                break
            inner.append(x)
        blocks.append({"eq": _equation, "try": _steps, "quiz": _quiz, "key": lambda ls: {"type": "key", "text": "\n".join(ls).strip()}}[kind](inner))
    flush()
    maths, missing = {}, [f"{b['name']}: {x}" for b in blocks if b["type"] == "eq" for x in b.pop("missing")]
    own: dict[str, tuple[str, str]] = {}
    for b in blocks:
        if b["type"] == "eq":
            own = b.pop("own") | own
    for src in re.findall(r"\$([^$\n]+)\$", body):
        maths[src], _, gone = parse_math(src, own)
        missing += [f"${src}$: {x}" for x in gone]
    return {"id": id, "title": title, "minutes": int(minutes), "summary": summary.strip(), "part": part["id"], "blocks": blocks, "math": maths,
            "guided": any(b["type"] == "try" for b in blocks), "missing": missing, "markdown": f"# {title}\n\n{summary}\n{body}".strip()}


@functools.lru_cache(maxsize=1)
def load() -> tuple[list[dict], dict[str, dict]]:
    parts, lessons = [], {}
    for path in sorted(FOLDER.glob("*.md")):
        head, *chunks = re.split(r"(?m)^(?=# )", path.read_text(encoding="utf-8").replace("\r\n", "\n"))
        id, title, colour, summary = (x.strip() for x in head.strip().removeprefix("@part").split("|"))
        part = {"id": id, "title": title, "colour": colour, "summary": summary, "lessons": []}
        for chunk in chunks:
            lesson = _lesson(chunk, part)
            if lesson["id"] in lessons:
                raise ValueError(f"Two lessons are called {lesson['id']}.")
            lessons[lesson["id"]] = lesson
            part["lessons"].append({k: lesson[k] for k in ("id", "title", "minutes", "summary", "guided")})
        parts.append(part)
    return parts, lessons


def outline() -> dict:
    parts, lessons = load()
    return {"parts": parts, "lessons": len(lessons), "minutes": sum(x["minutes"] for x in lessons.values())}


def lesson(id: str) -> dict:
    lessons = load()[1]
    if id not in lessons:
        raise ValueError(f"There is no lesson {id!r}. Lessons: {', '.join(lessons)}.")
    return {k: v for k, v in lessons[id].items() if k not in ("missing", "markdown")}


def lesson_text(id: str) -> str:
    lesson(id)
    return load()[1][id]["markdown"]
