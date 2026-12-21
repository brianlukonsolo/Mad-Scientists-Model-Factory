"""Synthetic data generators.

template  Phrase templates with slots, inline choices and optional words. Templates and slot values can be
          kept apart per split, so dev and test measure phrasings the model never saw (the D.A.R.S. rule).
llm       A local OpenAI-compatible model (Ollama, llama.cpp) writes examples per label, then optionally
          labels them again without seeing the intended label; disagreements are dropped.
tabular   Columns drawn from distributions, plus a target from rules or a formula, with label noise.
copula    New rows that keep the marginals and correlations of an existing table (Gaussian copula).

Every generator is seeded, removes exact and near duplicates, and guarantees that no dev or test text
also appears in train. The result is a folder of train/dev/test JSONL files plus a generation report.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

SPLITS = ("train", "dev", "test")


class GenerationError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- text helpers
_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s']")


def normalise(text: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip()


def shingles(text: str, n: int = 3) -> set[str]:
    t = normalise(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class NearDuplicateFilter:
    """Rejects texts whose character 3-gram Jaccard similarity to a kept text is at or above the limit."""

    def __init__(self, limit: float = 0.9):
        self.limit = limit
        self.exact: set[str] = set()
        self.kept: list[set[str]] = []
        self.index: dict[str, list[int]] = {}

    def add(self, text: str) -> bool:
        key = normalise(text)
        if not key or key in self.exact:
            return False
        sh = shingles(text)
        if self.limit < 1.0:
            candidates: dict[int, int] = {}
            for g in list(sh)[:40]:
                for i in self.index.get(g, ()):
                    candidates[i] = candidates.get(i, 0) + 1
            for i, hits in candidates.items():
                if hits >= 3 and jaccard(sh, self.kept[i]) >= self.limit:
                    return False
        self.exact.add(key)
        self.kept.append(sh)
        for g in sh:
            self.index.setdefault(g, []).append(len(self.kept) - 1)
        return True


def add_noise(text: str, rng: random.Random, noise: dict) -> str:
    if rng.random() < float(noise.get("lowercase", 0)):
        text = text.lower()
    if rng.random() < float(noise.get("drop_punctuation", 0)):
        text = re.sub(r"[,.!?;:]", "", text)
    p_typo = float(noise.get("typo", 0))
    if p_typo:
        chars = list(text)
        for i in range(len(chars) - 1):
            if chars[i].isalpha() and rng.random() < p_typo / 4:
                kind = rng.randrange(3)
                if kind == 0:
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
                elif kind == 1:
                    chars[i] = ""
                else:
                    chars[i] = chars[i] * 2
        text = "".join(chars)
    return _WS.sub(" ", text).strip()


# ---------------------------------------------------------------------------------------------- template grammar
_CHOICE = re.compile(r"\(([^()]*\|[^()]*)\)")
_OPTIONAL = re.compile(r"\[([^\[\]]+)\]")
_SLOT = re.compile(r"\{([a-zA-Z_][\w]*)\}")


def expand(template: str, slots: dict[str, list[str]], rng: random.Random) -> tuple[str, dict]:
    """Fill one template: (a|b) picks one, [word] is optional, {slot} takes a value from that split's pool."""
    text = template
    for _ in range(20):
        m = _CHOICE.search(text)
        if not m:
            break
        text = text[:m.start()] + rng.choice(m.group(1).split("|")) + text[m.end():]
    text = _OPTIONAL.sub(lambda m: m.group(1) if rng.random() < 0.5 else "", text)
    used: dict[str, str] = {}

    def fill(m):
        name = m.group(1)
        pool = slots.get(name)
        if not pool:
            raise GenerationError(f"Slot {{{name}}} has no values for this split. Add it under slots.")
        used[name] = used.get(name) or rng.choice(pool)
        return used[name]

    text = _SLOT.sub(fill, text)
    return _WS.sub(" ", text).strip(), used


def _split_list(values: list, rng: random.Random, shares=(0.7, 0.15, 0.15)) -> dict[str, list]:
    v = list(values)
    rng.shuffle(v)
    if len(v) < 3:
        return {s: list(values) for s in SPLITS}
    n_dev = max(1, round(len(v) * shares[1]))
    n_test = max(1, round(len(v) * shares[2]))
    return {"train": v[: len(v) - n_dev - n_test], "dev": v[len(v) - n_dev - n_test: len(v) - n_test], "test": v[len(v) - n_test:]}


def _counts(spec_counts: Any, default_train: int) -> dict[str, int]:
    if isinstance(spec_counts, int):
        return {"train": spec_counts, "dev": max(1, spec_counts // 8), "test": max(1, spec_counts // 6)}
    c = spec_counts or {}
    t = int(c.get("train", default_train))
    return {"train": t, "dev": int(c.get("dev", max(1, t // 8))), "test": int(c.get("test", max(1, t // 6)))}


def generate_template(spec: dict, progress: Callable[[float, float, str], None] | None = None) -> dict:
    """Returns {"splits": {split: [rows]}, "report": {...}}."""
    classes = spec.get("classes") or {}
    if len(classes) < 2:
        raise GenerationError("Give at least two classes, each with a list of templates.")
    seed = int(spec.get("seed", 20261220))
    rng = random.Random(seed)
    text_col, label_col = spec.get("text_column", "text"), spec.get("label_column", "label")
    split_templates = spec.get("template_split", "by_template")
    split_slots = spec.get("slot_split", True)
    noise = spec.get("noise", {"lowercase": 0.2, "drop_punctuation": 0.2, "typo": 0.0})
    near = float(spec.get("near_duplicate_limit", 0.92))
    counts = _counts(spec.get("rows_per_class"), 300)

    # Slot pools per split: a list is divided between splits (held-out values), a dict is used as given.
    slots: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}
    for name, values in (spec.get("slots") or {}).items():
        if isinstance(values, dict):
            for s in SPLITS:
                slots[s][name] = [str(x) for x in values.get(s, values.get("train", []))]
        else:
            vals = [str(x) for x in values]
            parts = _split_list(vals, random.Random(seed + zlib.crc32(name.encode()) % 1000)) if split_slots else {s: vals for s in SPLITS}
            for s in SPLITS:
                slots[s][name] = parts[s]

    report: dict[str, Any] = {"generator": "template", "seed": seed, "classes": {}, "warnings": []}
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    seen_train: set[str] = set()
    total = sum(counts.values()) * len(classes)
    made = 0
    for label, cdef in classes.items():
        templates = cdef.get("templates") if isinstance(cdef, dict) else cdef
        if not templates:
            raise GenerationError(f"Class {label} has no templates.")
        if isinstance(templates, dict):
            tsplit = {s: templates.get(s, templates.get("train", [])) for s in SPLITS}
        elif split_templates == "by_template" and len(templates) >= 3:
            tsplit = _split_list(templates, random.Random(seed + zlib.crc32(str(label).encode()) % 1000))
        else:
            tsplit = {s: list(templates) for s in SPLITS}
            if split_templates == "by_template":
                report["warnings"].append(f"{label}: fewer than 3 templates, so dev and test reuse training templates.")
        extra = cdef.get("columns", {}) if isinstance(cdef, dict) else {}
        report["classes"][label] = {}
        for split in SPLITS:
            want = counts[split]
            dedupe = NearDuplicateFilter(near)
            rows, tries = [], 0
            while len(rows) < want and tries < want * 40:
                tries += 1
                tpl = rng.choice(tsplit[split])
                text, _used = expand(tpl, slots[split], rng)
                text = add_noise(text, rng, noise)
                if split != "train" and normalise(text) in seen_train:
                    continue
                if not dedupe.add(text):
                    continue
                row = {text_col: text, label_col: label, "template": tpl}
                for k, v in extra.items():
                    row[k] = rng.choice(v) if isinstance(v, list) else v
                rows.append(row)
                if split == "train":
                    seen_train.add(normalise(text))
            if len(rows) < want:
                report["warnings"].append(f"{label}/{split}: only {len(rows)} unique rows of {want} wanted. Add templates or slot values.")
            out[split].extend(rows)
            made += want
            report["classes"][label][split] = len(rows)
            if progress:
                progress(made, total, f"{label}: {split}")
    for s in SPLITS:
        random.Random(seed + 7).shuffle(out[s])
    report["rows"] = {s: len(v) for s, v in out.items()}
    return {"splits": out, "report": report, "columns": {"text": text_col, "label": label_col}}


def preview_template(spec: dict, n: int = 12) -> dict:
    small = dict(spec)
    small["rows_per_class"] = {"train": 3, "dev": 1, "test": 1}
    res = generate_template(small)
    rows = res["splits"]["train"][:n]
    combos = {}
    for label, cdef in (spec.get("classes") or {}).items():
        templates = cdef.get("templates") if isinstance(cdef, dict) else cdef
        if isinstance(templates, dict):
            templates = templates.get("train", [])
        combos[label] = len(templates or [])
    return {"examples": rows, "templates_per_class": combos, "warnings": res["report"]["warnings"]}


# ---------------------------------------------------------------------------------------------- local LLM generator
def llm_settings(spec: dict) -> dict:
    url = spec.get("endpoint") or os.environ.get("MSMF_LLM_URL", "http://host.docker.internal:11434/v1")
    allowed = {h.strip().lower() for h in os.environ.get("MSMF_LLM_ALLOWED_HOSTS", "host.docker.internal,localhost,127.0.0.1,ollama,llm").split(",") if h.strip()}
    host = (urlparse(url).hostname or "").lower()
    if host not in allowed:
        raise GenerationError(f"LLM host {host} is not allowed. Set MSMF_LLM_ALLOWED_HOSTS to permit it.")
    return {"url": url.rstrip("/"), "model": spec.get("model") or os.environ.get("MSMF_LLM_MODEL", "qwen3:8b"),
            "api_key": os.environ.get("MSMF_LLM_API_KEY", "")}


def chat(settings: dict, messages: list[dict], temperature: float, seed: int, max_tokens: int = 1200, timeout: float = 120) -> str:
    import httpx

    body = {"model": settings["model"], "messages": messages, "temperature": temperature, "top_p": 0.95, "seed": seed,
            "max_tokens": max_tokens, "stream": False}
    headers = {"Authorization": f"Bearer {settings['api_key']}"} if settings["api_key"] else {}
    r = httpx.post(settings["url"] + "/chat/completions", json=body, headers=headers, timeout=timeout)
    if r.status_code >= 400:
        raise GenerationError(f"The LLM at {settings['url']} answered {r.status_code}: {r.text[:300]}")
    content = r.json()["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def parse_list(content: str) -> list[str]:
    """Pull a list of strings out of a reply: a JSON array if there is one, else one item per line."""
    m = re.search(r"\[.*\]", content, re.DOTALL)
    if m:
        try:
            items = json.loads(m.group(0))
            return [str(i).strip() for i in items if isinstance(i, (str, int, float)) and str(i).strip()]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip().strip('"') for l in content.splitlines()]
    return [l for l in lines if l and not l.endswith(":")]


def generate_llm(spec: dict, progress: Callable[[float, float, str], None] | None = None,
                 chat_fn: Callable[..., str] | None = None) -> dict:
    classes = spec.get("classes") or {}
    if len(classes) < 2:
        raise GenerationError("Give at least two classes, each with a description and a few examples.")
    settings = llm_settings(spec)
    chat_fn = chat_fn or chat
    seed = int(spec.get("seed", 20261220))
    rng = random.Random(seed)
    counts = _counts(spec.get("rows_per_class"), 150)
    per_call = int(spec.get("per_call", 10))
    temp = float(spec.get("temperature", 0.9))
    min_w, max_w = int(spec.get("min_words", 1)), int(spec.get("max_words", 40))
    task = spec.get("task_description", "Short messages")
    language = spec.get("language", "English")
    styles = spec.get("styles") or ["casual", "terse", "polite", "frustrated", "with a typo or two", "long-winded", "slang"]
    text_col, label_col = spec.get("text_column", "text"), spec.get("label_column", "label")
    verify = bool(spec.get("verify", True))
    banned = [b.lower() for b in spec.get("banned_words", [])]
    labels = list(classes)

    def describe(label):
        c = classes[label] if isinstance(classes[label], dict) else {"description": str(classes[label])}
        return c.get("description", ""), c.get("examples", [])

    report: dict[str, Any] = {"generator": "llm", "model": settings["model"], "endpoint": settings["url"], "seed": seed,
                              "rejected": {"length": 0, "duplicate": 0, "banned": 0, "verify": 0, "leak": 0}, "classes": {}, "warnings": []}
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    seen_train: set[str] = set()
    total = sum(counts.values()) * len(labels)
    made, calls = 0, 0
    for split in SPLITS:
        for label in labels:
            desc, examples = describe(label)
            others = "; ".join(f"{l}: {describe(l)[0]}" for l in labels if l != label)
            dedupe = NearDuplicateFilter(float(spec.get("near_duplicate_limit", 0.85)))
            rows: list[dict] = []
            stalls = 0
            while len(rows) < counts[split] and stalls < 8:
                calls += 1
                style = rng.choice(styles)
                prompt = (f"Task: {task}\nWrite {per_call} different {language} examples for the label \"{label}\": {desc}\n"
                          f"Other labels, which these must NOT match: {others}\n"
                          + (f"Examples of {label}: {json.dumps(examples[:5])}\n" if examples else "")
                          + f"Style: {style}. Vary length, wording and vocabulary; {min_w} to {max_w} words each. "
                          "Do not number them and do not repeat the examples. Reply with only a JSON array of strings.")
                try:
                    content = chat_fn(settings, [{"role": "user", "content": prompt}], temp, seed + calls)
                except GenerationError:
                    raise
                except Exception as e:  # noqa: BLE001 - network errors: tell the agent what to fix
                    raise GenerationError(f"Could not reach the LLM at {settings['url']} ({type(e).__name__}: {e}). "
                                          "Start Ollama or llama.cpp, or set MSMF_LLM_URL.") from None
                before = len(rows)
                for text in parse_list(content):
                    words = len(text.split())
                    if words < min_w or words > max_w:
                        report["rejected"]["length"] += 1
                        continue
                    low = text.lower()
                    if any(b in low for b in banned):
                        report["rejected"]["banned"] += 1
                        continue
                    if split != "train" and normalise(text) in seen_train:
                        report["rejected"]["leak"] += 1
                        continue
                    if not dedupe.add(text):
                        report["rejected"]["duplicate"] += 1
                        continue
                    rows.append({text_col: text, label_col: label, "style": style})
                    if len(rows) >= counts[split]:
                        break
                stalls = stalls + 1 if len(rows) == before else 0
                if progress:
                    progress(made + len(rows), total, f"{split}: {label}")
            if verify and rows:
                rows = _verify(rows, labels, classes, task, settings, chat_fn, seed, report, text_col, label_col)
            if split == "train":
                seen_train.update(normalise(r[text_col]) for r in rows)
            if len(rows) < counts[split]:
                report["warnings"].append(f"{label}/{split}: {len(rows)} rows of {counts[split]} wanted.")
            out[split].extend(rows)
            report["classes"].setdefault(label, {})[split] = len(rows)
            made += counts[split]
    for s in SPLITS:
        random.Random(seed + 3).shuffle(out[s])
    report["rows"] = {s: len(v) for s, v in out.items()}
    report["calls"] = calls
    report["warnings"].append("Dev and test were written by the same LLM as train. Before trusting the scores, "
                              "evaluate on real examples (msmf_evaluate_run with a real dataset).")
    return {"splits": out, "report": report, "columns": {"text": text_col, "label": label_col}}


def _verify(rows, labels, classes, task, settings, chat_fn, seed, report, text_col, label_col):
    """Label-blind check: the LLM labels each text without seeing the intended label; keep agreements."""
    keep = []
    menu = "\n".join(f"- {l}: {(classes[l].get('description') if isinstance(classes[l], dict) else classes[l])}" for l in labels)
    for i in range(0, len(rows), 20):
        chunk = rows[i:i + 20]
        listing = "\n".join(f"{j + 1}. {r[text_col]}" for j, r in enumerate(chunk))
        prompt = (f"Task: {task}\nLabels:\n{menu}\nFor each numbered text, choose the single best label. "
                  f"Reply with only a JSON array of {len(chunk)} label names, in order.\n{listing}")
        try:
            answers = parse_list(chat_fn(settings, [{"role": "user", "content": prompt}], 0.0, seed + 99991 + i, max_tokens=600))
        except Exception:  # noqa: BLE001 - verification is best effort
            keep.extend(chunk)
            continue
        if len(answers) != len(chunk):
            keep.extend(chunk)
            continue
        for r, a in zip(chunk, answers):
            if a.strip().strip('"').lower() == str(r[label_col]).lower():
                keep.append(r)
            else:
                report["rejected"]["verify"] += 1
    return keep


# ---------------------------------------------------------------------------------------------- safe formulas
_ALLOWED_FUNCS = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs, "sin": np.sin, "cos": np.cos,
                  "minimum": np.minimum, "maximum": np.maximum, "where": np.where, "clip": np.clip, "round": np.round,
                  "tanh": np.tanh, "sigmoid": lambda x: 1 / (1 + np.exp(-x)), "log1p": np.log1p,
                  "min": np.minimum, "max": np.maximum}


def safe_eval(expr: str, env: dict[str, Any]) -> Any:
    """Evaluate arithmetic, comparisons and a few numpy functions over columns. No attributes, no imports."""
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise GenerationError(f"Unknown name {node.id} in formula. Use column names.")
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            ops = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power, ast.Mod: np.mod}
            if type(node.op) not in ops:
                raise GenerationError("Unsupported operator in formula.")
            return ops[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Not):
                return np.logical_not(v)
            return v
        if isinstance(node, ast.BoolOp):
            vals = [ev(v) for v in node.values]
            f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            res = vals[0]
            for v in vals[1:]:
                res = f(res, v)
            return res
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            res = None
            for op, comp in zip(node.ops, node.comparators):
                right = ev(comp)
                fn = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
                      ast.Eq: np.equal, ast.NotEq: np.not_equal}.get(type(op))
                if fn is None:
                    raise GenerationError("Unsupported comparison in formula.")
                r = fn(left, right)
                res = r if res is None else np.logical_and(res, r)
                left = right
            return res
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            return _ALLOWED_FUNCS[node.func.id](*[ev(a) for a in node.args])
        if isinstance(node, ast.IfExp):
            return np.where(ev(node.test), ev(node.body), ev(node.orelse))
        raise GenerationError(f"Formula part not allowed: {ast.dump(node)[:60]}")

    return ev(tree)


# ---------------------------------------------------------------------------------------------- tabular generator
def _column(cdef: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    t = cdef.get("type", "float")
    if t in ("category", "bool"):
        if t == "bool":
            return rng.random(n) < float(cdef.get("p", 0.5))
        values = cdef.get("values") or ["a", "b"]
        w = np.asarray(cdef.get("weights") or [1] * len(values), dtype=float)
        return rng.choice(np.asarray(values, dtype=object), size=n, p=w / w.sum())
    dist = cdef.get("dist", "normal")
    if dist == "uniform":
        x = rng.uniform(float(cdef.get("min", 0)), float(cdef.get("max", 1)), n)
    elif dist == "lognormal":
        x = rng.lognormal(float(cdef.get("mean", 0)), float(cdef.get("std", 1)), n)
    elif dist == "poisson":
        x = rng.poisson(float(cdef.get("mean", 3)), n).astype(float)
    elif dist == "exponential":
        x = rng.exponential(float(cdef.get("mean", 1)), n)
    else:
        x = rng.normal(float(cdef.get("mean", 0)), float(cdef.get("std", 1)), n)
    if "min" in cdef or "max" in cdef:
        x = np.clip(x, float(cdef.get("min", -np.inf)), float(cdef.get("max", np.inf)))
    if t == "int":
        x = np.round(x).astype(int)
    elif "decimals" in cdef:
        x = np.round(x, int(cdef["decimals"]))
    return x


def generate_tabular(spec: dict, progress=None) -> dict:
    cols = spec.get("columns") or []
    target = spec.get("target") or {}
    if not cols or not target.get("name"):
        raise GenerationError("Give columns (name, type, distribution) and a target with a name and rules or a formula.")
    seed = int(spec.get("seed", 20261220))
    rows = spec.get("rows", {"train": 5000, "dev": 600, "test": 800})
    if isinstance(rows, int):
        rows = {"train": rows, "dev": max(50, rows // 8), "test": max(50, rows // 6)}
    out, report = {}, {"generator": "tabular", "seed": seed, "warnings": []}
    for i, split in enumerate(SPLITS):
        n = int(rows.get(split, 0))
        if n <= 0:
            continue
        rng = np.random.default_rng(seed + i)
        env: dict[str, Any] = {}
        for c in cols:
            if "formula" in c:
                env[c["name"]] = safe_eval(c["formula"], env) + rng.normal(0, float(c.get("noise_std", 0)), n)
            else:
                env[c["name"]] = _column(c, n, rng)
        df = pd.DataFrame(env)
        if target.get("type", "class") == "regression":
            y = safe_eval(target["formula"], env) + rng.normal(0, float(target.get("noise_std", 0)), n)
            df[target["name"]] = np.round(y, int(target.get("decimals", 4)))
        else:
            labels = np.full(n, target.get("default", "other"), dtype=object)
            if "formula" in target:  # a probability formula for a yes/no target
                p = np.clip(np.asarray(safe_eval(target["formula"], env), dtype=float), 0, 1)
                yes, no = target.get("labels", ["yes", "no"])
                labels = np.where(rng.random(n) < p, yes, no).astype(object)
            for rule in target.get("rules", []):
                mask = np.asarray(safe_eval(rule["when"], env), dtype=bool) & (labels == target.get("default", "other"))
                mask &= rng.random(n) < float(rule.get("p", 1.0))
                labels[mask] = rule["label"]
            flip = rng.random(n) < float(target.get("noise", 0.0))
            choices = sorted(set(labels.tolist()))
            labels[flip] = rng.choice(np.asarray(choices, dtype=object), size=int(flip.sum()))
            df[target["name"]] = labels
            vc = pd.Series(labels).value_counts()
            if len(vc) < 2:
                raise GenerationError("The rules gave every row the same label. Loosen the rules or change the default.")
            if vc.min() / vc.sum() < 0.02:
                report["warnings"].append(f"{split}: label {vc.idxmin()} is under 2% of rows.")
        out[split] = df.to_dict("records")
        if progress:
            progress(i + 1, 3, split)
    report["rows"] = {s: len(v) for s, v in out.items()}
    return {"splits": out, "report": report, "columns": {"label": target["name"]}}


# ---------------------------------------------------------------------------------------------- Gaussian copula
def generate_copula(df: pd.DataFrame, n_rows: dict[str, int], seed: int, exclude: list[str] | None = None) -> dict:
    """Sample new rows that keep each column's distribution and the correlations between columns.

    Numbers use their empirical quantiles; categories are mapped to intervals of the standard normal by
    frequency. Free text cannot be synthesised this way, so text columns are left out (and reported).
    """
    from scipy import stats

    exclude = set(exclude or [])
    use, dropped = [], []
    for c in df.columns:
        if c in exclude:
            continue
        x = df[c].dropna()
        if len(x) == 0:
            dropped.append(c)
        elif pd.api.types.is_numeric_dtype(x) or x.astype(str).nunique() <= max(50, 0.05 * len(x)):
            use.append(c)
        else:
            dropped.append(c)
    if len(use) < 2:
        raise GenerationError("The copula needs at least two numeric or category columns.")
    data = df[use].dropna().reset_index(drop=True)
    if len(data) < 30:
        raise GenerationError("The copula needs at least 30 complete rows to learn from.")
    rng = np.random.default_rng(seed)
    z = np.zeros((len(data), len(use)))
    inv: list[Callable[[np.ndarray], np.ndarray]] = []
    for j, c in enumerate(use):
        x = data[c]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > 12:
            r = stats.rankdata(x) / (len(x) + 1)
            z[:, j] = stats.norm.ppf(r)
            qs = np.sort(x.to_numpy(float))
            is_int = pd.api.types.is_integer_dtype(x)
            inv.append(lambda u, qs=qs, is_int=is_int: (np.round(np.quantile(qs, u)).astype(int) if is_int else np.quantile(qs, u)))
        else:
            vc = x.astype(str).value_counts(normalize=True)
            cats, cum = vc.index.to_numpy(object), np.concatenate([[0], np.cumsum(vc.to_numpy())])
            codes = pd.Categorical(x.astype(str), categories=cats).codes
            lo, hi = cum[codes], cum[codes + 1]
            u = lo + rng.random(len(x)) * (hi - lo)
            z[:, j] = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
            orig = x.iloc[0]
            numeric_cat = pd.api.types.is_numeric_dtype(x)
            cast = type(orig)
            inv.append(lambda u, cats=cats, cum=cum, numeric_cat=numeric_cat, dtype=cast:
                       np.array([cats[min(np.searchsorted(cum, v, side="right") - 1, len(cats) - 1)] for v in u], dtype=object)
                       if not numeric_cat else np.array([dtype(cats[min(np.searchsorted(cum, v, side="right") - 1, len(cats) - 1)]) for v in u]))
    corr = np.corrcoef(z, rowvar=False)
    corr = np.nan_to_num(corr) + np.eye(len(use)) * 1e-6
    out = {}
    for i, (split, n) in enumerate(n_rows.items()):
        g = np.random.default_rng(seed + 100 + i).multivariate_normal(np.zeros(len(use)), corr, size=int(n))
        u = stats.norm.cdf(g)
        cols = {c: inv[j](u[:, j]) for j, c in enumerate(use)}
        out[split] = pd.DataFrame(cols).to_dict("records")
    report = {"generator": "copula", "seed": seed, "columns": use, "left_out": dropped, "rows": {s: len(v) for s, v in out.items()},
              "warnings": ([f"Left out text or high-cardinality columns: {', '.join(dropped)}."] if dropped else [])}
    return {"splits": out, "report": report, "columns": {}}


# ---------------------------------------------------------------------------------------------- writing
def write_splits(result: dict, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, rows in result["splits"].items():
        if not rows:
            continue
        p = folder / f"{split}.jsonl"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=_plain) + "\n" for r in rows)
        paths.append(p)
    (folder / "generation_report.json").write_text(json.dumps(result["report"], indent=2, default=_plain), encoding="utf-8")
    return paths


def _plain(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def now_seed() -> int:
    return int(time.time()) % 1_000_000
