"""Turn input columns into a sparse feature matrix: TF-IDF for text, scaled numbers, one-hot categories.

The fitted featurizer saves to plain JSON, so it can be inspected and reloaded without pickle.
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
        self.vectorizer = None
        self.num_stats: dict[str, tuple[float, float, float]] = {}  # median, mean, std
        self.categories: dict[str, list[str]] = {}

    @classmethod
    def plan(cls, spec: FeatureSpec, columns: list[dict], inputs: list[str]) -> "Featurizer":
        kinds = {c["name"]: c["kind"] for c in columns}
        text = [c for c in inputs if kinds.get(c) in ("text", "complex")]
        num = [c for c in inputs if kinds.get(c) == "numeric"]
        cat = [c for c in inputs if kinds.get(c) == "category"]
        return cls(spec, text, num, cat)

    def describe(self) -> dict:
        return {"text": self.text_cols, "numeric": self.num_cols, "category": self.cat_cols}

    def _text(self, df: pd.DataFrame) -> list[str]:
        if len(self.text_cols) == 1:
            return df[self.text_cols[0]].fillna("").astype(str).tolist()
        return df[self.text_cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()

    def fit(self, df: pd.DataFrame) -> "Featurizer":
        if self.text_cols:
            from sklearn.feature_extraction.text import TfidfVectorizer

            min_df = self.spec.min_df if len(df) >= 50 * self.spec.min_df else 1
            self.vectorizer = TfidfVectorizer(max_features=self.spec.max_features, ngram_range=(1, self.spec.ngram_max),
                                              min_df=min_df, sublinear_tf=True, dtype=np.float32, token_pattern=TOKEN_PATTERN)
            self.vectorizer.fit(self._text(df))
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
        d = len(self.vectorizer.vocabulary_) if self.vectorizer is not None else 0
        return d + len(self.num_cols) + sum(len(v) + 1 for v in self.categories.values())

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        blocks = []
        if self.vectorizer is not None:
            blocks.append(self.vectorizer.transform(self._text(df)).astype(np.float32))
        if self.num_cols:
            cols = []
            for c in self.num_cols:
                med, mean, std = self.num_stats[c]
                x = pd.to_numeric(df[c], errors="coerce").fillna(med).to_numpy(np.float32)
                cols.append((x - mean) / std)
            blocks.append(sparse.csr_matrix(np.stack(cols, axis=1)))
        for c in self.cat_cols:
            cats = self.categories[c]
            index = {v: i for i, v in enumerate(cats)}
            ids = df[c].astype(str).map(lambda v: index.get(v, len(cats))).to_numpy()
            m = sparse.csr_matrix((np.ones(len(ids), np.float32), (np.arange(len(ids)), ids)), shape=(len(ids), len(cats) + 1))
            blocks.append(m)
        if not blocks:
            raise ValueError("No usable input columns.")
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def to_dict(self) -> dict:
        out = {"spec": self.spec.model_dump(), "text_cols": self.text_cols, "num_cols": self.num_cols, "cat_cols": self.cat_cols,
               "num_stats": self.num_stats, "categories": self.categories}
        if self.vectorizer is not None:
            out["tfidf"] = {"vocabulary": {k: int(v) for k, v in self.vectorizer.vocabulary_.items()},
                            "idf": self.vectorizer.idf_.astype(float).tolist(),
                            "ngram_max": self.spec.ngram_max}
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Featurizer":
        f = cls(FeatureSpec(**d["spec"]), d["text_cols"], d["num_cols"], d["cat_cols"])
        f.num_stats = {k: tuple(v) for k, v in d["num_stats"].items()}
        f.categories = d["categories"]
        if "tfidf" in d:
            from sklearn.feature_extraction.text import TfidfVectorizer

            t = d["tfidf"]
            v = TfidfVectorizer(ngram_range=(1, t["ngram_max"]), sublinear_tf=True, dtype=np.float32, token_pattern=TOKEN_PATTERN,
                                vocabulary=t["vocabulary"])
            v.idf_ = np.asarray(t["idf"], dtype=np.float64)
            f.vectorizer = v
        return f
