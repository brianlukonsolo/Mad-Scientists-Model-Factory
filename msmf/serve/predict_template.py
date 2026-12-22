"""The predict.py that ships inside every release package. It needs only onnxruntime and numpy
(plus tokenizers for transformer and embedding models, pillow for image models)."""

PREDICT_PY = r'''"""Run this model without MSMF.

    pip install -r requirements.txt
    python predict.py "first input" "second input"
    python predict.py --file inputs.txt          (one input per line)
    python predict.py --json '[{"col": "value"}]' (models with several input columns)

From Python:
    from predict import Model
    m = Model(".")
    m.predict(["some text"])  ->  [{"label": ..., "confidence": ..., "top": [...]}]
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

WORD_TOKEN = re.compile(r"(?u)\b\w+\b")
CNN_TOKEN = re.compile(r"\w+", re.UNICODE)
SPACES = re.compile(r"\s\s+")


class Tfidf:
    """Matches scikit-learn's TfidfVectorizer (lowercase, sublinear tf, l2 norm) for the saved vocabulary."""

    def __init__(self, t: dict):
        self.analyzer = t.get("analyzer", "word")
        self.lo, self.hi = t.get("ngram_range", [1, 2])
        self.vocab = t["vocabulary"]
        self.idf = np.asarray(t["idf"], dtype=np.float64)

    def grams(self, text: str) -> list[str]:
        text = text.lower()
        out = []
        if self.analyzer == "word":
            toks = WORD_TOKEN.findall(text)
            lo = self.lo
            if lo == 1:
                out = list(toks)
                lo = 2
            for n in range(lo, min(self.hi + 1, len(toks) + 1)):
                out += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
            return out
        text = SPACES.sub(" ", text)
        for w in text.split():
            w = " " + w + " "
            for n in range(self.lo, self.hi + 1):
                offset = 0
                out.append(w[offset:offset + n])
                while offset + n < len(w):
                    offset += 1
                    out.append(w[offset:offset + n])
                if offset == 0:
                    break
        return out

    def transform(self, texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.idf)), np.float32)
        for r, t in enumerate(texts):
            counts: dict[int, int] = {}
            for g in self.grams(t):
                j = self.vocab.get(g)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                X[r, j] = (1.0 + math.log(c)) * self.idf[j]
            norm = float(np.sqrt((X[r] ** 2).sum()))
            if norm > 0:
                X[r] /= norm
        return X


class Model:
    def __init__(self, folder: str | Path = "."):
        self.dir = Path(folder)
        self.b = json.loads((self.dir / "bundle.json").read_text(encoding="utf-8"))
        self.sess = ort.InferenceSession(str(self.dir / self.b["model"]), providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        fam = self.b["family"]
        self.tok = None
        if self.b.get("tokenizer"):
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(self.dir / self.b["tokenizer"] / "tokenizer.json"))
            self.tok.enable_truncation(self.b["max_length"])
            pad = self.tok.token_to_id("[PAD]") or self.tok.token_to_id("<pad>") or 0
            self.tok.enable_padding(pad_id=pad)
        if fam == "vector":
            self.feat = json.loads((self.dir / self.b["featurizer"]).read_text(encoding="utf-8"))
            self.tfidf = [Tfidf(t) for t in self.feat.get("tfidf") or []]
            if self.b.get("kind") == "embeddings" and not self.b.get("graph_includes_encoder"):
                raise RuntimeError("This model mixes sentence embeddings with numeric or category columns, so it needs "
                                   "the sentence encoder at run time. Run it inside MSMF instead.")
        if fam == "textcnn":
            self.vocab = json.loads((self.dir / self.b["vocab"]).read_text(encoding="utf-8"))

    # ---- inputs ----
    def _rows(self, rows: list) -> list[dict]:
        cols = self.b["inputs"]
        out = []
        for r in rows:
            if isinstance(r, dict):
                out.append(r)
            elif len(cols) == 1:
                out.append({cols[0]: r})
            else:
                raise ValueError(f"This model reads several columns ({', '.join(cols)}); pass each row as a dict.")
        return out

    def _text(self, rows: list[dict], cols: list[str]) -> list[str]:
        def s(v):
            return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
        return [" | ".join(s(r.get(c)) for c in cols) for r in rows]

    def _features(self, rows: list[dict]) -> dict:
        fam = self.b["family"]
        if fam == "vector":
            f = self.feat
            if self.b.get("kind") == "embeddings":
                texts = [self.b.get("prefix", "") + t for t in self._text(rows, f["text_cols"])]
                return self._tokens(texts)
            blocks = []
            texts = self._text(rows, f["text_cols"]) if f["text_cols"] else None
            for v in self.tfidf:
                blocks.append(v.transform(texts))
            if f["num_cols"]:
                cols = []
                for c in f["num_cols"]:
                    med, mean, std = f["num_stats"][c]
                    vals = []
                    for r in rows:
                        try:
                            x = float(r.get(c))
                            x = med if math.isnan(x) else x
                        except (TypeError, ValueError):
                            x = med
                        vals.append((x - mean) / std)
                    cols.append(vals)
                blocks.append(np.asarray(cols, np.float32).T)
            for c in f["cat_cols"]:
                cats = f["categories"][c]
                index = {v: i for i, v in enumerate(cats)}
                m = np.zeros((len(rows), len(cats) + 1), np.float32)
                for i, r in enumerate(rows):
                    m[i, index.get(str(r.get(c)), len(cats))] = 1
                blocks.append(m)
            return {"features": np.concatenate(blocks, axis=1).astype(np.float32)}
        if fam == "textcnn":
            L = self.b["max_length"]
            ids = np.zeros((len(rows), L), np.int64)
            for i, t in enumerate(self._text(rows, self.b["inputs"])):
                seq = [self.vocab.get(w, 1) for w in CNN_TOKEN.findall(t.lower())][:L]
                ids[i, :len(seq)] = seq
            return {"input_ids": ids}
        if fam == "transformer":
            return self._tokens(self._text(rows, self.b["inputs"]))
        if fam == "image":
            from PIL import Image

            s = self.b["image_size"]
            mean, std = np.asarray(self.b["mean"], np.float32), np.asarray(self.b["std"], np.float32)
            arrs = []
            for r in rows:
                with Image.open(r[self.b["inputs"][0]]) as im:
                    im = im.convert("RGB")
                    short = int(s * 1.14)
                    w, h = im.size
                    if w <= h:
                        im = im.resize((short, int(short * h / w)), Image.BILINEAR)
                    else:
                        im = im.resize((int(short * w / h), short), Image.BILINEAR)
                    w, h = im.size
                    top, left = int(round((h - s) / 2.0)), int(round((w - s) / 2.0))
                    im = im.crop((left, top, left + s, top + s))
                    a = (np.asarray(im, np.float32) / 255.0 - mean) / std
                    arrs.append(a.transpose(2, 0, 1))
            return {"pixel_values": np.stack(arrs).astype(np.float32)}
        raise ValueError(f"Unknown model family {fam}")

    def _tokens(self, texts: list[str]) -> dict:
        enc = self.tok.encode_batch(texts)
        return {"input_ids": np.asarray([e.ids for e in enc], np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in enc], np.int64)}

    # ---- outputs ----
    def logits(self, rows: list) -> np.ndarray:
        feeds = self._features(self._rows(rows))
        return self.sess.run(["logits"], {k: feeds[k] for k in self.input_names})[0]

    def predict(self, rows: list, top_k: int = 3) -> list[dict]:
        z = self.logits(rows).astype(np.float64)
        if self.b["task"] == "classification":
            z = z / float(self.b.get("temperature") or 1.0)
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            labels = self.b["labels"]
            out = []
            for row in p:
                order = np.argsort(-row)[:top_k]
                out.append({"label": labels[order[0]], "confidence": round(float(row[order[0]]), 4),
                            "clarify": bool(row[order[0]] < float(self.b.get("threshold") or 0)),  # too unsure: ask instead of answering
                            "top": [{"label": labels[j], "p": round(float(row[j]), 4)} for j in order]})
            return out
        if self.b["task"] == "multilabel":
            p = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
            labels, cut = self.b["labels"], float(self.b.get("label_threshold") or 0.5)
            out = []
            for row in p:
                got = sorted(labels[j] for j in range(len(labels)) if row[j] >= cut)
                out.append({"label": ", ".join(got) or "(none)", "labels": got,
                            "top": [{"label": labels[j], "p": round(float(row[j]), 4)} for j in np.argsort(-row)[:top_k]]})
            return out
        mean, std = self.b.get("y_scale") or (0.0, 1.0)
        return [{"value": float(v * std + mean)} for v in z[:, 0]]


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if args[0] == "--file":
        rows = [l.rstrip("\n") for l in open(args[1], encoding="utf-8") if l.strip()]
    elif args[0] == "--json":
        rows = json.loads(args[1])
    else:
        rows = args
    model = Model(Path(__file__).parent)
    for r, p in zip(rows, model.predict(rows)):
        print(json.dumps({"input": r, **p}, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''
