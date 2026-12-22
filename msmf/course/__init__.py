"""The machine learning course: lessons in lessons/*.md, read by people on the Learn page and by agents with msmf_course.

A lesson starts with `# id | Title | minutes` and a one-line summary. Its body is Markdown with $inline maths$ and blocks:

    :::eq       name, math, plain, words, example, symbols   an equation in symbols, plain algebra and words
    :::try      guided steps, one action each: - [go=node:trainer; at=Learning rate; do=set:train.lr=0.01] What to do and why
    :::quiz     Q: question, - wrong, + right, A: explanation
    :::demo     neuron | caption                              an interactive diagram
    :::key      the idea to take away

A guided step says where to go (`go=node:x` or `go=tab:x`), which control to show (`at=`, by the words on the screen) and what
the person does with it. Without `do` the step is for looking. The app checks the rest:

    do=set:train.lr=0.01    change a pipeline setting to this value, by typing or choosing
    do=pick:4               the same for a box that is not part of the pipeline
    do=fill:some text       type anything; the text is what "Do it for me" types
    do=change:a|b|c         replace the value with another one from this list
    do=press                press it; with `wait=words` the step lasts until those words show, with `wait=!words` until they are gone
    do=run, do=job          press it and wait for the run or the job to finish

Two optional lines come before the steps. `setup: train.lr=0.001; ...` changes the practice project before the lesson, which always
starts from the same settings. `needs: run` makes sure that there is a trained model to look at.

Each part file starts with `@part id | Title | colour | summary`.
"""

from __future__ import annotations

import functools
import json
import re
import zlib
from pathlib import Path

from ..speech import plain
from .maths import parse_math, spoken, symbol_line

FOLDER = Path(__file__).parent / "lessons"
DEMOS = ("neuron", "descent", "softmax", "activation", "size", "overfit", "threshold", "embedding", "convolution", "attention", "schedule",
         "quantise", "clusters")
NODES = ("data", "fields", "split", "features", "layers", "output", "trainer", "evaluator", "export")
TABS = ("data", "training", "evaluation", "errors", "runs", "releases", "card", "jobs", "activity", "workspace")
GO = re.compile(rf"(node:({'|'.join(NODES)})|tab:({'|'.join(TABS)}))$")
DO = re.compile(r"(run|job|press|set:[a-z_.0-9]+=[\w.\-]+|pick:[\w.\-]+|fill:.{3,}|change:\w+(\|\w+)+)$")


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
    steps, setup, needs = [], {}, False
    for line in lines:
        if line.startswith("setup:"):
            setup = {k.strip(): _value(v.strip()) for k, v in (p.split("=", 1) for p in line[6:].split(";"))}
            continue
        if line.strip() == "needs: run":
            needs = True
            continue
        m = re.match(r"-\s*(?:\[([^\]]*)\]\s*)?(.+)$", line)
        if m:
            opts = dict(p.strip().split("=", 1) for p in (m[1] or "").split(";") if p.strip())
            steps.append({"text": m[2], "go": opts.get("go"), "at": opts.get("at"), "do": opts.get("do"), "wait": opts.get("wait")})
        elif line.strip():
            steps[-1]["text"] += " " + line.strip()
    return {"type": "try", "steps": steps, "setup": setup, "needs_run": needs}


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def setup(id: str) -> dict:
    """What a lesson changes in the practice project before its first guided step: {"train.lr": 0.001}."""
    return next((b["setup"] for b in lesson(id)["blocks"] if b["type"] == "try"), {})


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
    for b in blocks:
        b["say"] = _say(b, maths)
    return {"id": id, "title": title, "minutes": int(minutes), "summary": summary.strip(), "part": part["id"], "blocks": blocks, "math": maths,
            "guided": any(b["type"] == "try" for b in blocks), "missing": missing, "markdown": f"# {title}\n\n{summary}\n{body}".strip()}


def _say(b: dict, maths: dict) -> str:
    """What to read aloud for a block: the words around the pictures, and an equation the way a teacher would say it."""

    def words(text: str) -> str:
        return plain(re.sub(r"\$([^$\n]+)\$", lambda m: spoken(maths[m[1]]), text))

    match b["type"]:
        case "text":
            return words(b["text"])
        case "eq":
            return plain("\n\n".join(x for x in (f"{b['name']}.", b["words"], f"For example. {b['example']}" if b["example"] else "") if x))
        case "key":
            return "Remember. " + words(b["text"])
        case "quiz":
            options = " ".join(f"{i}: {o.rstrip('.')}." for i, o in enumerate(b["options"], 1))
            return plain(f"Check yourself. {b['question']} {options}")
        case "demo":
            return plain(f"There is a picture here that you can play with. {b['caption']}")
        case _:
            return "Now try it in the app."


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
