"""Turn input columns into a feature matrix for linear and MLP models.

kind="tfidf"       TF-IDF words (and optionally character n-grams, which survive typos), sparse.
kind="embeddings"  A frozen sentence encoder from the Hugging Face Hub, mean-pooled and L2-normalised, dense.
Numbers are standardised and categories one-hot encoded in both cases.

The fitted featurizer saves to plain JSON (vocabulary, idf, statistics), so it can be inspected and
reloaded without pickle, and ported to another runtime.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .spec import FeatureSpec

TOKEN_PATTERN = r"(?u)\b\w+\b"


class Featurizer:
    def __init__(self, spec: FeatureSpec, text_cols: list[str], num_cols: list[str], cat_cols: list[str]):
        self.spec = spec
        self.text_cols, self.num_cols, self.cat_cols = text_cols, num_cols, cat_cols
        self.vectorizers: list = []  # tfidf: word and/or char_wb
        self.num_stats: dict[str, tuple[float, float, float]] = {}  # median, mean, std
        self.categories: dict[str, list[str]] = {}
        self.encoder = None  # embeddings: an Encoder, attached by the caller
        self.embed_dim = 0

    @classmethod
    def plan(cls, spec: FeatureSpec, columns: list[dict], inputs: list[str]) -> Featurizer:
        kinds = {c["name"]: c["kind"] for c in columns}
        text = [c for c in inputs if kinds.get(c) in ("text", "complex")]
        num = [c for c in inputs if kinds.get(c) == "numeric"]
        cat = [c for c in inputs if kinds.get(c) == "category"]
        return cls(spec, text, num, cat)

    @property
    def dense(self) -> bool:
        return self.spec.kind == "embeddings"

    def describe(self) -> dict:
        d = {"kind": self.spec.kind, "text": self.text_cols, "numeric": self.num_cols, "category": self.cat_cols}
        if self.spec.kind == "embeddings":
            d["encoder"] = self.spec.encoder
        else:
            d["analyzer"] = self.spec.analyzer
        return d

    def text(self, df: pd.DataFrame) -> list[str]:
        if not self.text_cols:
            return []
        if len(self.text_cols) == 1:
            return df[self.text_cols[0]].fillna("").astype(str).tolist()
        return df[self.text_cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()

    def _make_vectorizers(self, vocabularies: list[dict] | None = None) -> list:
        from sklearn.feature_extraction.text import TfidfVectorizer

        out = []
        kinds = {"word": ["word"], "char_wb": ["char_wb"], "both": ["word", "char_wb"]}[self.spec.analyzer]
        for i, kind in enumerate(kinds):
            vocab = vocabularies[i] if vocabularies else None
            if kind == "word":
                v = TfidfVectorizer(max_features=self.spec.max_features, ngram_range=(1, self.spec.ngram_max), sublinear_tf=True,
                                    dtype=np.float32, token_pattern=TOKEN_PATTERN, vocabulary=vocab)
            else:
                v = TfidfVectorizer(max_features=self.spec.max_features, analyzer="char_wb", ngram_range=(2, self.spec.char_ngram_max),
                                    sublinear_tf=True, dtype=np.float32, vocabulary=vocab)
            out.append(v)
        return out

    def fit(self, df: pd.DataFrame) -> Featurizer:
        if self.text_cols and self.spec.kind == "tfidf":
            min_df = self.spec.min_df if len(df) >= 50 * self.spec.min_df else 1
            self.vectorizers = self._make_vectorizers()
            texts = self.text(df)
            for v in self.vectorizers:
                v.set_params(min_df=min_df)
                v.fit(texts)
        if self.text_cols and self.spec.kind == "embeddings":
            if self.encoder is None:
                raise ValueError("Attach an encoder before fitting embedding features.")
            self.embed_dim = self.encoder.dim
        for c in self.num_cols:
            x = pd.to_numeric(df[c], errors="coerce")
            med = float(x.median()) if x.notna().any() else 0.0
            x = x.fillna(med)
            self.num_stats[c] = (med, float(x.mean()), float(x.std() or 1.0))
        for c in self.cat_cols:
            vc = df[c].astype(str).value_counts()
            self.categories[c] = vc.index[: self.spec.max_categories].tolist()
        return self

    @property
    def dim(self) -> int:
        d = sum(len(v.vocabulary_) for v in self.vectorizers) if self.spec.kind == "tfidf" else self.embed_dim
        return d + len(self.num_cols) + sum(len(v) + 1 for v in self.categories.values())

    def _tabular(self, df: pd.DataFrame) -> list:
        blocks = []
        if self.num_cols:
            cols = []
            for c in self.num_cols:
                med, mean, std = self.num_stats[c]
                x = pd.to_numeric(df[c], errors="coerce").fillna(med).to_numpy(np.float32)
                cols.append((x - mean) / std)
            blocks.append(np.stack(cols, axis=1).astype(np.float32))
        for c in self.cat_cols:
            cats = self.categories[c]
            index = {v: i for i, v in enumerate(cats)}
            other = len(cats)  # unseen categories share the last slot
            ids = df[c].astype(str).map(lambda v, index=index, other=other: index.get(v, other)).to_numpy()
            m = np.zeros((len(ids), len(cats) + 1), np.float32)
            m[np.arange(len(ids)), ids] = 1
            blocks.append(m)
        return blocks

    def transform(self, df: pd.DataFrame, cache=None):
        """Sparse CSR for TF-IDF, a dense float32 array for embeddings."""
        if self.spec.kind == "embeddings":
            blocks = []
            if self.text_cols:
                blocks.append(self.encoder.encode(self.text(df), cache=cache))
            blocks += self._tabular(df)
            if not blocks:
                raise ValueError("No usable input columns.")
            return np.concatenate(blocks, axis=1).astype(np.float32)
        blocks = []
        texts = self.text(df) if self.vectorizers else None
        for v in self.vectorizers:
            blocks.append(v.transform(texts).astype(np.float32))
        blocks += [sparse.csr_matrix(b) for b in self._tabular(df)]
        if not blocks:
            raise ValueError("No usable input columns.")
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def to_dict(self) -> dict:
        out = {"spec": self.spec.model_dump(), "text_cols": self.text_cols, "num_cols": self.num_cols, "cat_cols": self.cat_cols,
               "num_stats": self.num_stats, "categories": self.categories, "embed_dim": self.embed_dim}
        if self.vectorizers:
            out["tfidf"] = [{"analyzer": v.analyzer, "ngram_range": list(v.ngram_range), "token_pattern": v.token_pattern,
                             "lowercase": True, "sublinear_tf": True, "norm": "l2",
                             "vocabulary": {k: int(i) for k, i in v.vocabulary_.items()}, "idf": v.idf_.astype(float).tolist()}
                            for v in self.vectorizers]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> Featurizer:
        f = cls(FeatureSpec(**d["spec"]), d["text_cols"], d["num_cols"], d["cat_cols"])
        f.num_stats = {k: tuple(v) for k, v in d["num_stats"].items()}
        f.categories = d["categories"]
        f.embed_dim = d.get("embed_dim", 0)
        tf = d.get("tfidf")
        if isinstance(tf, dict):  # files from MSMF 0.1 held one word vectorizer
            tf = [{"analyzer": "word", "vocabulary": tf["vocabulary"], "idf": tf["idf"]}]
        if tf:
            f.vectorizers = f._make_vectorizers([t["vocabulary"] for t in tf])
            for v, t in zip(f.vectorizers, tf):
                v.idf_ = np.asarray(t["idf"], dtype=np.float64)
        return f


class Encoder:
    """A frozen Hugging Face sentence encoder: mean pooling over the last hidden state, then L2 normalisation."""

    def __init__(self, name: str, max_length: int = 128, device: str | None = None, batch_size: int = 256):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name, self.max_length, self.batch_size = name, max_length, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).float().to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)
        self.prefix = "query: " if "e5" in name.lower() else ""

    def encode(self, texts: list[str], cache=None) -> np.ndarray:
        import hashlib

        import torch

        key = None
        if cache is not None:
            h = hashlib.sha256()
            h.update(f"{self.name}|{self.max_length}|".encode())
            for t in texts:
                h.update(t.encode("utf-8", "replace"))
                h.update(b"\x1f")
            key = cache / f"{h.hexdigest()[:40]}.npy"
            if key.exists():
                return np.load(key)
        out = []
        amp = self.device == "cuda" and torch.cuda.is_bf16_supported()
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                chunk = [self.prefix + t for t in texts[i:i + self.batch_size]]
                enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
                out.append(pooled.cpu().numpy())
        arr = np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)
        if key is not None:
            key.parent.mkdir(parents=True, exist_ok=True)
            np.save(key, arr)
        return arr
