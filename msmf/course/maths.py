r"""Reads the small LaTeX-like notation of the lessons into a tree that the Learn page draws, with an explanation on every symbol.

Notation: letters, numbers, operators, \name symbols, {groups}, _sub, ^sup, \frac{a}{b}, \sqrt{x}, \hat{x}, \bar{x}, \text{word}.
An equation can explain its own symbols (`w_i = weight i | what it does`); SYMBOLS covers the ones that mean the same everywhere.
"""

from __future__ import annotations

import re

GLYPHS = {"sum": "∑", "prod": "∏", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "eta": "η", "theta": "θ", "lambda": "λ",
          "mu": "μ", "sigma": "σ", "tau": "τ", "pi": "π", "phi": "φ", "Delta": "Δ", "nabla": "∇", "partial": "∂", "times": "×", "cdot": "·", "div": "÷",
          "le": "≤", "ge": "≥", "ne": "≠", "approx": "≈", "in": "∈", "infty": "∞", "leftarrow": "←", "rightarrow": "→", "odot": "⊙", "pm": "±",
          "dots": "…", "mid": "∣", "sim": "∼", "ell": "ℓ", "norm": "‖", "lfloor": "⌊", "rceil": "⌉", "argmax": "argmax", "log": "log", "max": "max", "min": "min", "exp": "exp",
          "cos": "cos", "tanh": "tanh", "softmax": "softmax", "relu": "ReLU", "E": "𝔼"}
BIG = ("sum", "prod")

SYMBOLS: dict[str, tuple[str, str]] = {
    r"\sum": ("sum, the Greek capital letter sigma", "Add up everything that follows, once for each count. The start is written below it and the end above it."),
    r"\prod": ("product, the Greek capital letter pi", "Multiply together everything that follows, once for each count."),
    "=": ("equals", "The left side has the same value as the right side."), "+": ("plus", "Add."), "-": ("minus", "Subtract, or make negative."),
    "/": ("divided by", "Divide the left by the right."), r"\times": ("times", "Multiply."), r"\cdot": ("dot", "Multiply. For two lists, multiply matching items and add up."),
    r"\div": ("divided by", "Divide the left by the right."), r"\approx": ("approximately equals", "Close to, but not exactly equal."),
    r"\leftarrow": ("becomes", "Replace the value on the left with the result on the right."), r"\rightarrow": ("goes to", "Turns into, or moves towards."),
    r"\le": ("less than or equal to", "The left is smaller than, or the same as, the right."), r"\ge": ("greater than or equal to", "The left is bigger than, or the same as, the right."),
    r"\ne": ("not equal to", "The two sides differ."), r"\in": ("in", "Is a member of."), r"\pm": ("plus or minus", "Go this far in both directions."),
    "<": ("less than", "The left is smaller than the right."), ">": ("greater than", "The left is bigger than the right."),
    "(": ("open bracket", "Work out what is inside the brackets first."), ")": ("close bracket", "End of the bracketed part."),
    "[": ("open square bracket", "Start of a group or list."), "]": ("close square bracket", "End of a group or list."),
    ",": ("comma", "Separates two items."), ":": ("to", "Compared with."), "!": ("not", "Leaves something out."), r"\dots": ("and so on", "The pattern continues."), r"\mid": ("given", "Read the right side as already known."),
    "|": ("size bars", "The size of what is between the bars, ignoring a minus sign."), r"\norm": ("length bars", "The length of the list of numbers between the bars."),
    r"\log": ("natural logarithm", "Asks: e (about 2.718) to what power gives this number? The log of 1 is 0. The log of a number between 0 and 1 is negative."),
    r"\exp": ("exponential", "e (about 2.718) raised to this power. Always positive, and grows very fast."), "e": ("e, about 2.718", "A fixed number used for smooth growth. e to a power is always positive."),
    r"\max": ("maximum", "Take the largest of the values."), r"\min": ("minimum", "Take the smallest of the values."),
    r"\argmax": ("arg max", "Which choice gives the largest value. It returns the choice, not the value."),
    r"\cos": ("cosine", "A smooth wave between 1 and minus 1."), r"\pi": ("pi, about 3.142", "Half a full turn, measured in radians."),
    r"\tanh": ("tanh", "An S-shaped curve that squeezes any number to between minus 1 and 1."),
    r"\softmax": ("softmax", "Turns a list of scores into probabilities that add up to 1."), r"\relu": ("ReLU", "Keeps positive numbers and turns negative ones into 0."),
    r"\sigma": ("sigma", "The sigmoid: an S-shaped curve that squeezes any number to between 0 and 1."),
    r"\eta": ("eta, the learning rate", "How big a step each update takes."), r"\odot": ("element by element", "Multiply matching items, and keep them as a list."),
    r"\partial": ("partial derivative", "How much one thing changes when you nudge only one other thing."),
    r"\nabla": ("gradient", "The list of slopes, one for each weight. It points uphill."),
    r"\Delta": ("delta, a change", "The difference between two values."), r"\infty": ("infinity", "Larger than any number."),
    r"\sim": ("drawn from", "Picked at random from."), r"\E": ("expected value", "The average you would get over many tries."),
    r"\lfloor": ("round: start", "Round what is inside to the nearest whole number."), r"\rceil": ("round: end", "End of the part to round."),
    r"\sqrt": ("square root", "The number that, multiplied by itself, gives what is inside."), r"\frac": ("fraction", "Divide the top by the bottom."),
    "^2": ("squared", "Multiplied by itself."), "^3": ("cubed", "Multiplied by itself three times."), "^T": ("transpose", "The table flipped so that rows become columns."),
    "^{-1}": ("inverse", "One divided by it."),
    # Letters that keep one meaning through the course
    "x": ("x, the input", "What goes into the model: one number, or a list of them."), "y": ("y, the right answer", "The true label or value from your data."),
    r"\hat{y}": ("y hat, the prediction", "What the model says. The hat means estimated."), "w": ("w, a weight", "How strongly an input counts. Training changes it."),
    "b": ("b, the bias", "A starting value added whatever the input is. Training changes it."), "z": ("z, a score", "The raw result before it is turned into a probability."),
    "p": ("p, a probability", "Between 0 (never) and 1 (certain)."), "L": ("L, the loss", "How wrong the model is. Smaller is better."),
    "n": ("n, a count", "How many there are."), "N": ("N, a count", "How many examples there are."), "i": ("i, a counter", "Points at one item: first, second, third, and so on."),
    "j": ("j, a counter", "Points at one item in a second list."), "k": ("k, a counter", "Points at one item, often one label."), "K": ("K, a count", "How many labels there are."),
    "t": ("t, the step", "Which step of training this is."), "d": ("d, a size", "How many numbers are in the list."),
}

TOKEN = re.compile(r"\s*(\\[A-Za-z]+|\d+(?:[.,]\d+)*%?|[A-Za-z]'?|[^\s])")


def symbol_line(line: str) -> tuple[str, tuple[str, str]]:
    key, _, rest = line.partition(" = ")
    name, _, text = rest.partition("|")
    return re.sub(r"\s", "", key), (name.strip(), text.strip())


class _Parser:
    def __init__(self, source: str, symbols: dict[str, tuple[str, str]]):
        self.s, self.at, self.own = source, 0, symbols
        self.used: dict[str, dict] = {}
        self.missing: list[str] = []

    def peek(self) -> str:
        m = TOKEN.match(self.s, self.at)
        return m[1] if m else ""

    def take(self) -> str:
        m = TOKEN.match(self.s, self.at)
        if not m:
            raise ValueError(f"The maths ends too early: {self.s}")
        self.at = m.end()
        return m[1]

    def tip(self, key: str, shown: dict | None = None, need: bool = True) -> dict | None:
        key = re.sub(r"\s", "", key)
        found = self.own.get(key) or SYMBOLS.get(key)
        if not found:
            if need:
                self.missing.append(key)
            return None
        if shown is not None and key not in self.used:
            self.used[key] = {"math": shown, "name": found[0], "text": found[1]}
        return {"name": found[0], "text": found[1]}

    def group(self) -> dict:
        if self.peek() != "{":
            return self.base()[0]
        self.take()
        row = self.row("}")
        self.take()
        return row

    def row(self, end: str = "") -> dict:
        items = []
        while self.peek() and self.peek() != end:
            items.append(self.item())
        return items[0] if len(items) == 1 else {"k": "row", "c": items}

    def base(self) -> tuple[dict, str]:
        """One symbol without its explanation, and the key to look it up by (empty when it needs none)."""
        start = self.at
        t = self.take()
        if t == "{":
            row = self.row("}")
            self.take()
            return row, ""
        if t == r"\frac":
            a, b = self.group(), self.group()
            return {"k": "frac", "a": a, "b": b}, ""
        if t == r"\sqrt":
            return {"k": "sqrt", "a": self.group(), "tip": self.tip(t)}, ""
        if t in (r"\hat", r"\bar", r"\text"):
            self.take()
            end = self.s.index("}", self.at)
            word, self.at = self.s[self.at:end].strip(), end + 1
            shown = {"k": "word", "s": word} if t == r"\text" else {"k": "sym", "s": GLYPHS.get(word.removeprefix("\\"), word) + ("\u0302" if t == r"\hat" else "\u0304")}
            return shown, re.sub(r"\s", "", self.s[start:self.at])
        if t[0].isdigit():
            return {"k": "num", "s": t}, ""
        if t.startswith("\\"):
            if t[1:] not in GLYPHS:
                raise ValueError(f"Unknown symbol {t} in {self.s}")
            g = GLYPHS[t[1:]]
            kind = "big" if t[1:] in BIG else "word" if len(g) > 1 else "op" if t[1:] in ("times", "cdot", "div", "le", "ge", "ne", "approx", "in", "leftarrow", "rightarrow", "mid", "odot", "pm", "sim") else "sym"
            return {"k": kind, "s": g}, t
        return {"k": "sym" if t[0].isalpha() else "op", "s": "−" if t == "-" else t}, t

    def item(self) -> dict:
        start = self.at
        node, key = self.base()
        lo = hi = None
        lo_src = hi_src = ""
        while self.peek() in ("_", "^") and self.peek():
            mark, at = self.take(), self.at
            part = self.group()
            if mark == "_":
                lo, lo_src = part, self.s[at:self.at]
            else:
                hi, hi_src = part, self.s[at:self.at]
        if lo is None and hi is None:
            return node | ({"tip": self.tip(key, node)} if key else {})
        if node["k"] == "big":
            return node | {"lo": lo, "hi": hi, "tip": self.tip(key, node)}
        whole = {"k": "scr", "b": node, "lo": lo, "hi": hi}
        if t := self.tip(self.s[start:self.at], whole, need=False):
            self._forgive(lo_src + hi_src)
            return whole | {"tip": t}
        if hi is not None and lo is not None and key:  # x_i^2: explain x_i as one thing and the power apart
            cut = self.s[start:self.at].rindex("^")
            inner = {"k": "scr", "b": node, "lo": lo, "hi": None}
            if self.s[start:self.at].index("_") < cut and (t := self.tip(self.s[start:self.at][:cut], inner, need=False)):
                self._forgive(lo_src)
                return {"k": "scr", "b": inner | {"tip": t}, "lo": None, "hi": self._power(hi, hi_src)}
        whole["b"] = node | ({"tip": self.tip(key, node)} if key else {})
        if hi is not None:
            whole["hi"] = self._power(hi, hi_src)
        return whole

    def _power(self, hi: dict, src: str) -> dict:
        t = self.tip("^" + src, need=False)
        if t:
            self._forgive(src)
            return hi | {"tip": t}
        return hi

    def _forgive(self, src: str) -> None:
        """Parts of a symbol explained as a whole need no explanation of their own."""
        self.missing = [m for m in self.missing if m not in re.sub(r"\s", "", src)]


def parse_math(source: str, symbols: dict[str, tuple[str, str]]) -> tuple[dict, list[dict], list[str]]:
    """The tree to draw, the symbols it uses with their explanations, and any symbol nobody explained."""
    p = _Parser(source, symbols)
    tree = p.row()
    keep = [v for k, v in p.used.items() if k in symbols or k.startswith("\\") or k.isalpha() or "_" in k]
    return tree, keep, p.missing


def spoken(node: dict) -> str:
    """The words for an inline formula, from the names of its symbols: "w, the weight" is read as "w"."""

    def short(n: dict) -> str:
        return n["tip"]["name"].split(",")[0].strip() if n.get("tip") else str(n.get("s", ""))

    k = node["k"]
    if k == "row":
        return " ".join(x for x in map(spoken, node["c"]) if x)
    if k == "frac":
        return f"{spoken(node['a'])} over {spoken(node['b'])}"
    if k == "sqrt":
        return f"the square root of {spoken(node['a'])}"
    if k == "scr":
        if node.get("tip"):
            return short(node)
        low = f" {spoken(node['lo'])}" if node.get("lo") else ""
        high = spoken(node["hi"]) if node.get("hi") else ""
        power = {"2": " squared", "3": " cubed", "": ""}.get(high, f" {high}" if (node["hi"] or {}).get("tip") else f" to the power {high}")
        return spoken(node["b"]) + low + power
    if k == "op" and node.get("s") in ("(", ")", "[", "]", ",", "|"):
        return "," if node["s"] == "," else ""
    return str(node.get("s", "")) if k in ("num", "word") else short(node)
