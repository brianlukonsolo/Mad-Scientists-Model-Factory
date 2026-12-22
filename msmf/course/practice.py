"""The practice project of the course: short customer messages in four groups, small enough to train in seconds.

It is easy but not perfect on purpose. Some messages touch two subjects, some phrases appear only in dev and test, and a few
dev labels are wrong, so the lessons on errors and data quality have something real to find.
"""

from __future__ import annotations

import random

NAME = "Practice: customer messages"
DATASET = "practice-messages"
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
