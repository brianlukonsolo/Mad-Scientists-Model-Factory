"""The practice project of the course: short customer messages in four groups, small enough to train in seconds.

It is easy but not perfect on purpose. Some messages touch two subjects, some phrases appear only in dev and test, and a few
dev labels are wrong, so the lessons on errors and data quality have something real to find.
"""

from __future__ import annotations

import random
from typing import Any

NAME = "Practice: customer messages"
DATASET = "practice-messages"
GOOD = 0.7  # test accuracy from which a run is worth showing in a lesson; some lessons train a bad model on purpose
PIPELINE = {"inputs": ["text"], "target": "label", "template": "linear", "description": "The practice project of the Learn course. Change anything.",
            "config": {"fields": {"slice": "channel"}, "train": {"lr": 0.01, "batch_size": 32, "epochs": 15, "patience": 4}}}
LABELS = {
    "refund": ["I want my money back", "please refund {it}", "how do I return {it}", "I was charged twice", "cancel my order and pay me back", "the refund has not arrived",
               "you billed the wrong amount", "I would like to send {it} back"],
    "delivery": ["where is my parcel", "{it} has not arrived", "the courier left {it} next door", "my delivery is late", "the tracking page shows nothing",
                 "can you ship {it} to a new address", "when will {it} be delivered", "the box went to the wrong house"],
    "technical": ["{it} will not turn on", "the app keeps crashing", "I cannot log in", "the screen on {it} is frozen", "{it} makes a strange noise", "the update broke {it}",
                  "how do I reset {it}", "it says error every time I press start"],
    "praise": ["I love {it}", "thank you for the quick help", "{it} works perfectly", "best shop I have used", "your team was so kind", "{it} is better than I hoped",
               "five stars from me", "I will tell all my friends about {it}"],
}
HELD_OUT = {
    "refund": ["give me a repayment for {it}", "there is an extra payment on my card"],
    "delivery": ["the van never came", "still waiting for {it} in the post"],
    "technical": ["{it} loses power after a minute", "the button on {it} does nothing"],
    "praise": ["what a lovely surprise {it} was", "really happy with {it}"],
}
ITEMS = ["the lamp", "my headphones", "the kettle", "this keyboard", "the camera", "my new phone", "the speaker", "the jacket", "this printer", "the watch"]
OPENERS = ["", "", "", "hi, ", "hello, ", "good morning, ", "hey, ", "sorry to bother you, "]
CLOSERS = ["", "", "", " thanks", " please help", " today", " again", " as soon as you can"]
SIZES = {"train": 1200, "dev": 240, "test": 320}


def rows(seed: int = 7) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    names, out, seen = list(LABELS), {}, set()
    for split, size in SIZES.items():
        got: list[dict] = []
        while len(got) < size:
            label = names[len(got) % len(names)]
            new = split != "train" and rng.random() < 0.22
            item = rng.choice(ITEMS)
            text = rng.choice(HELD_OUT[label] if new else LABELS[label]).format(it=item)
            if rng.random() < 0.18:  # two subjects in one message; the second one is what the sender wants
                other = rng.choice([x for x in names if x != label])
                text = f"{rng.choice(LABELS[other]).format(it=item)}, but {text}"
            text = rng.choice(OPENERS) + text + rng.choice(CLOSERS)
            if rng.random() < 0.12:
                i = rng.randrange(1, len(text) - 1)
                text = text[:i] + text[i + 1:]
            if text in seen:
                continue
            seen.add(text)
            got.append({"text": text, "label": label, "channel": rng.choice(["email", "chat", "phone"])})
        out[split] = got
    for r in rng.sample(out["dev"], 6):
        r["label"] = rng.choice([x for x in names if x != r["label"]])
    for got in out.values():
        rng.shuffle(got)
    return out


def state(lesson: dict | None = None, step: int = 0) -> dict:
    """The settings of the practice project just before a guided step: where every lesson starts, what this lesson sets up first, and
    what the steps before this one did."""
    from ..models.spec import TEMPLATE_DEFAULTS

    out: dict[str, Any] = {"model": {"template": PIPELINE["template"]}, "fields": {"inputs": PIPELINE["inputs"], "target": PIPELINE["target"], **PIPELINE["config"]["fields"]},
                           "train": dict(PIPELINE["config"]["train"]), "features": {}, "evaluate": {}}
    block = next((b for b in (lesson or {}).get("blocks", []) if b["type"] == "try"), None)
    if not block:
        return out
    for path, value in block["setup"].items():
        _set(out, path, value)
    for s in block["steps"][:max(0, step)]:
        do, _, what = (s["do"] or "").partition(":")
        if do == "set":
            path, _, value = what.partition("=")
            _set(out, path, _value(value))
            if path == "model.template" and value not in ("mlp", "plugin"):  # these need settings of their own, and the canvas sets them too
                out["train"].update(TEMPLATE_DEFAULTS[value]["train"])
            if s["at"] == "Large":
                out["model"]["hidden"] = [_layer(u) for u in (1024, 512, 256, 128)]
            if s["at"] == "Constant":
                out["model"]["hidden"] = [_layer(512)] * 3
        elif s["at"] == "Add a gate":
            out["evaluate"]["gates"] = [{"metric": "macro_f1", "op": ">=", "value": 0.8, "set": "test"}]
        elif s["at"] == "Add a golden test":
            out["evaluate"]["golden"] = [{"input": "", "expected": "delivery", "note": "", "tolerance": 0}]
        elif s["at"] == "Golden 1 input":
            out["evaluate"]["golden"][0]["input"] = what
    return out


def _layer(units: int) -> dict:
    return {"units": units, "activation": "gelu", "dropout": 0.1}


def _set(out: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    if keys[:2] == ["model", "hidden"]:
        out["model"].setdefault("hidden", [_layer(u) for u in (512, 256, 128)])
    at: Any = out
    for k in keys[:-1]:
        at = at[int(k)] if isinstance(at, list) else at.setdefault(k, {})
    at[keys[-1]] = value


def _value(text: str) -> Any:
    from . import _value

    return _value(text)
