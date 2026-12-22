"""Model families behind one interface, used by training, evaluation, prediction and export.

An adapter knows how to turn DataFrame rows into model inputs, build the network, run a forward pass,
save what it needs next to the weights, and load itself back from a run folder.

    vector       linear / mlp over a Featurizer (TF-IDF or sentence embeddings)
    textcnn      word ids -> embeddings -> 1-D convolutions, trained from scratch
    transformer  a pretrained Hugging Face encoder, fine-tuned end to end
    image        a pretrained torchvision backbone, fine-tuned end to end
"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .builder import build as build_mlp
from .builder import layer_table as mlp_layer_table
from .features import Encoder, Featurizer
from .spec import FeatureSpec, ModelSpec

WORD = re.compile(r"\w+", re.UNICODE)
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def family(template: str) -> str:
    return {"linear": "vector", "mlp": "vector", "plugin": "vector"}.get(template, template)


def text_of(df: pd.DataFrame, cols: list[str]) -> list[str]:
    if len(cols) == 1:
        return df[cols[0]].fillna("").astype(str).tolist()
    return df[cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()


class Adapter:
    family = "base"

    def __init__(self, model: ModelSpec, features: FeatureSpec, inputs: list[str], columns: list[dict], device: str = "cpu"):
        self.spec, self.fspec, self.inputs, self.columns, self.device = model, features, inputs, columns, device
        kinds = {c["name"]: c["kind"] for c in columns}
        self.kinds = kinds
        self.text_cols = [c for c in inputs if kinds.get(c) in ("text", "complex", "category")] or list(inputs)

    # --- data ---
    def fit(self, train: pd.DataFrame, cache: Path | None = None) -> None: ...

    def prepare(self, df: pd.DataFrame, cache: Path | None = None) -> Any:
        raise NotImplementedError

    def size(self, prepared: Any) -> int:
        return len(prepared)

    def collate(self, prepared: Any, idx: np.ndarray, train: bool = False):
        raise NotImplementedError

    # --- model ---
    def build(self, out_dim: int):
        raise NotImplementedError

    def forward(self, net, batch):
        return net(batch)

    def in_dim(self) -> int:
        return 0

    def layers(self, out_dim: int, net=None) -> list[dict]:
        return []

    # --- files ---
    def save(self, run_dir: Path) -> None: ...

    def meta(self) -> dict:
        return {"family": self.family, "model": self.spec.model_dump(), "features": self.fspec.model_dump(), "inputs": self.inputs,
                "columns": [c for c in self.columns if c["name"] in self.inputs]}

    def describe(self) -> dict:
        return {"family": self.family}


# ---------------------------------------------------------------------------------------------- vector (linear, mlp)
class VectorAdapter(Adapter):
    family = "vector"
    plugin_file: Path | None = None  # the run's own copy of its plugin

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.feat = Featurizer.plan(self.fspec, self.columns, self.inputs)
        if self.fspec.kind == "embeddings" and self.feat.text_cols:
            self.feat.encoder = Encoder(self.fspec.encoder, self.fspec.encoder_max_length, self.device)

    def fit(self, train, cache=None):
        self.feat.fit(train)

    def prepare(self, df, cache=None):
        return self.feat.transform(df, cache=cache)

    def size(self, prepared):
        return prepared.shape[0]

    def collate(self, prepared, idx, train=False):
        import torch

        x = prepared[idx]
        x = x.toarray() if hasattr(x, "toarray") else x
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device, non_blocking=True)

    def in_dim(self):
        return self.feat.dim

    def build(self, out_dim):
        return build_mlp(self.spec, self.feat.dim, out_dim, self.plugin_file)

    def layers(self, out_dim, net=None):
        rows = mlp_layer_table(self.spec, self.feat.dim, out_dim)
        if self.spec.template == "plugin":
            rows[1].update(name=f"Plugin {self.spec.plugin}", params=sum(p.numel() for p in net.parameters()) if net is not None else 0)
        if self.fspec.kind == "embeddings":
            rows[0]["name"] = f"Input ({self.fspec.encoder.split('/')[-1]} embeddings)"
        return rows

    def save(self, run_dir):
        (run_dir / "featurizer.json").write_text(json.dumps(self.feat.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, run_dir: Path, meta: dict, device: str):
        a = cls.__new__(cls)
        Adapter.__init__(a, ModelSpec(**meta["model"]), FeatureSpec(**meta["features"]), meta["inputs"], meta["columns"], device)
        if a.spec.template == "plugin":
            from ..plugins import check_run_plugin

            a.plugin_file = check_run_plugin(run_dir)
        a.feat = Featurizer.from_dict(json.loads((run_dir / "featurizer.json").read_text(encoding="utf-8")))
        if a.fspec.kind == "embeddings" and a.feat.text_cols:
            a.feat.encoder = Encoder(a.fspec.encoder, a.fspec.encoder_max_length, device)
        return a

    def describe(self):
        return {"family": "vector", **self.feat.describe(), "in_dim": self.feat.dim}


# ---------------------------------------------------------------------------------------------- textcnn
class TextCNNAdapter(Adapter):
    family = "textcnn"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.vocab: dict[str, int] = {}

    def fit(self, train, cache=None):
        counts = Counter(w for t in text_of(train, self.text_cols) for w in WORD.findall(t.lower()))
        words = [w for w, c in counts.most_common(self.spec.vocab_size - 2) if c >= 1]
        self.vocab = {w: i + 2 for i, w in enumerate(words)}  # 0 = padding, 1 = unknown

    def prepare(self, df, cache=None):
        L = self.spec.max_length
        out = np.zeros((len(df), L), np.int64)
        for i, t in enumerate(text_of(df, self.text_cols)):
            ids = [self.vocab.get(w, 1) for w in WORD.findall(t.lower())][:L]
            out[i, :len(ids)] = ids
        return out

    def collate(self, prepared, idx, train=False):
        import torch

        return torch.from_numpy(prepared[idx]).to(self.device, non_blocking=True)

    def build(self, out_dim):
        import torch
        from torch import nn

        spec, V = self.spec, len(self.vocab) + 2

        class TextCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(V, spec.embed_dim, padding_idx=0)
                self.convs = nn.ModuleList([nn.Conv1d(spec.embed_dim, spec.filters, k, padding=k // 2) for k in spec.kernel_sizes])
                self.drop = nn.Dropout(spec.head_dropout + 0.3)
                self.head = nn.Linear(spec.filters * len(spec.kernel_sizes), out_dim)

            def forward(self, ids):
                x = self.embed(ids).transpose(1, 2)
                mask = (ids != 0).unsqueeze(1)
                pooled = []
                for conv in self.convs:
                    h = torch.relu(conv(x))[:, :, : ids.shape[1]]
                    h = h.masked_fill(~mask, -1e4)
                    pooled.append(h.max(dim=2).values)
                return self.head(self.drop(torch.cat(pooled, dim=1)))

        return TextCNN()

    def in_dim(self):
        return self.spec.max_length

    def layers(self, out_dim, net=None):
        V, E, F, K = len(self.vocab) + 2, self.spec.embed_dim, self.spec.filters, self.spec.kernel_sizes
        rows = [{"name": "Input (word ids)", "kind": "input", "units": self.spec.max_length, "params": 0},
                {"name": "Word embeddings", "kind": "hidden", "units": E, "params": V * E}]
        rows += [{"name": f"Conv width {k}", "kind": "hidden", "units": F, "params": E * F * k + F} for k in K]
        rows.append({"name": "Output", "kind": "output", "units": out_dim, "params": F * len(K) * out_dim + out_dim})
        return rows

    def save(self, run_dir):
        (run_dir / "vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, run_dir, meta, device):
        a = cls(ModelSpec(**meta["model"]), FeatureSpec(**meta["features"]), meta["inputs"], meta["columns"], device)
        a.vocab = json.loads((run_dir / "vocab.json").read_text(encoding="utf-8"))
        return a

    def describe(self):
        return {"family": "textcnn", "vocab": len(self.vocab) + 2, "max_length": self.spec.max_length}


# ---------------------------------------------------------------------------------------------- transformer
class TransformerAdapter(Adapter):
    family = "transformer"

    def __init__(self, *a, source: str | None = None, **k):
        super().__init__(*a, **k)
        from transformers import AutoTokenizer

        self.source = source or self.spec.base_model
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.max_len_seen = 0

    def prepare(self, df, cache=None):
        enc = self.tokenizer(text_of(df, self.text_cols), truncation=True, max_length=self.spec.max_length)
        ids = enc["input_ids"]
        self.max_len_seen = max([self.max_len_seen] + [len(i) for i in ids[:5000]])
        return ids

    def collate(self, prepared, idx, train=False):
        import torch

        rows = [prepared[i] for i in idx]
        L = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.full((len(rows), L), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), L), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, :len(r)] = torch.tensor(r, dtype=torch.long)
            mask[j, :len(r)] = 1
        return {"input_ids": ids.to(self.device, non_blocking=True), "attention_mask": mask.to(self.device, non_blocking=True)}

    def build(self, out_dim):
        from transformers import AutoModelForSequenceClassification

        net = AutoModelForSequenceClassification.from_pretrained(self.source, num_labels=out_dim, ignore_mismatched_sizes=True)
        if net.config.pad_token_id is None and self.tokenizer.pad_token_id is not None:
            net.config.pad_token_id = self.tokenizer.pad_token_id
        n = self.spec.freeze_layers
        if n:
            for name, p in net.named_parameters():
                if "embeddings" in name or any(re.search(rf"\blayers?\.{i}\.", name) for i in range(n)):
                    p.requires_grad = False
        return net

    def forward(self, net, batch):
        return net(**batch).logits

    def in_dim(self):
        return self.spec.max_length

    def layers(self, out_dim, net=None):
        cfg = getattr(net, "config", None)
        hidden = int(getattr(cfg, "hidden_size", 384) or 384)
        n_layers = int(getattr(cfg, "num_hidden_layers", 6) or 6)
        total = sum(p.numel() for p in net.parameters()) if net is not None else 0
        per = max(0, (total - hidden * out_dim) // max(1, n_layers + 1))
        rows = [{"name": "Input (tokens)", "kind": "input", "units": self.spec.max_length, "params": 0},
                {"name": "Token embeddings", "kind": "hidden", "units": hidden, "params": per}]
        rows += [{"name": f"Encoder layer {i + 1}" + (" (frozen)" if i < self.spec.freeze_layers else ""), "kind": "hidden",
                  "units": hidden, "params": per} for i in range(n_layers)]
        rows.append({"name": "Output", "kind": "output", "units": out_dim, "params": hidden * out_dim + out_dim})
        return rows

    def save(self, run_dir):
        self.tokenizer.save_pretrained(run_dir / "tokenizer")

    def save_model(self, net, run_dir: Path):
        net.save_pretrained(run_dir / "hf_model", safe_serialization=True)

    @classmethod
    def load(cls, run_dir, meta, device):
        tok_dir = run_dir / "tokenizer"
        a = cls(ModelSpec(**meta["model"]), FeatureSpec(**meta["features"]), meta["inputs"], meta["columns"], device,
                source=str(tok_dir) if tok_dir.exists() else None)
        return a

    def describe(self):
        return {"family": "transformer", "base_model": self.spec.base_model, "max_length": self.spec.max_length,
                "longest_input_tokens": self.max_len_seen}


# ---------------------------------------------------------------------------------------------- image
class ImageAdapter(Adapter):
    family = "image"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        imgs = [c for c in self.inputs if self.kinds.get(c) == "image"]
        if not imgs:
            raise ValueError("The image template needs an input column of image file paths.")
        self.col = imgs[0]
        self.pool = ThreadPoolExecutor(max_workers=8)

    def prepare(self, df, cache=None):
        return df[self.col].astype(str).tolist()

    def _tf(self, train: bool):
        from torchvision import transforms as T

        s = self.spec.image_size
        if train:
            return T.Compose([T.RandomResizedCrop(s, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        return T.Compose([T.Resize(int(s * 1.14)), T.CenterCrop(s), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def collate(self, prepared, idx, train=False):
        import torch
        from PIL import Image

        tf = self._tf(train)

        def load(path):
            with Image.open(path) as im:
                return tf(im.convert("RGB"))

        imgs = list(self.pool.map(load, [prepared[i] for i in idx]))
        return torch.stack(imgs).to(self.device, non_blocking=True)

    def build(self, out_dim):
        from torch import nn
        from torchvision import models

        name = self.spec.backbone
        weights = "DEFAULT" if self.spec.pretrained else None
        net = getattr(models, name)(weights=weights)
        if hasattr(net, "fc"):
            net.fc = nn.Sequential(nn.Dropout(self.spec.head_dropout), nn.Linear(net.fc.in_features, out_dim))
            head = net.fc
        else:
            last = net.classifier[-1]
            net.classifier[-1] = nn.Linear(last.in_features, out_dim)
            head = net.classifier
        if self.spec.freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
            for p in head.parameters():
                p.requires_grad = True
        return net

    def in_dim(self):
        return self.spec.image_size

    def layers(self, out_dim, net=None):
        total = sum(p.numel() for p in net.parameters()) if net is not None else 0
        s = self.spec.image_size
        return [{"name": f"Input ({s}x{s} RGB)", "kind": "input", "units": s, "params": 0},
                {"name": f"{self.spec.backbone} backbone" + (" (frozen)" if self.spec.freeze_backbone else ""), "kind": "hidden",
                 "units": 512, "params": total},
                {"name": "Output", "kind": "output", "units": out_dim, "params": 0}]

    @classmethod
    def load(cls, run_dir, meta, device):
        return cls(ModelSpec(**meta["model"]), FeatureSpec(**meta["features"]), meta["inputs"], meta["columns"], device)

    def describe(self):
        return {"family": "image", "backbone": self.spec.backbone, "image_size": self.spec.image_size}


ADAPTERS = {"vector": VectorAdapter, "textcnn": TextCNNAdapter, "transformer": TransformerAdapter, "image": ImageAdapter}


def make_adapter(model: ModelSpec, features: FeatureSpec, inputs: list[str], columns: list[dict], device: str) -> Adapter:
    return ADAPTERS[family(model.template)](model, features, inputs, columns, device)


# ---------------------------------------------------------------------------------------------- loading a trained model
class LoadedModel:
    """A finished run, ready to predict: adapter + network + labels + calibration."""

    def __init__(self, run_dir: Path, device: str = "cpu"):
        import torch

        self.run_dir = run_dir
        if (run_dir / "model.json").exists():
            meta = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
        else:  # runs from MSMF 0.1 were all TF-IDF + MLP
            cfg = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]
            meta = {"family": "vector", "model": cfg["model"], "features": cfg["features"], "inputs": cfg["fields"]["inputs"], "columns": []}
        lab = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
        self.meta, self.task, self.labels = meta, lab["task"], lab["labels"]
        self.y_scale = lab.get("y_scale")
        self.temperature = float(lab.get("temperature") or 1.0)
        self.device = device
        fam = meta["family"]
        self.adapter = ADAPTERS[fam].load(run_dir, meta, device)
        self.threshold = float(lab.get("threshold") or 0.0)  # below it, ask instead of answering
        self.label_threshold = float(lab.get("label_threshold") or 0.5)
        out_dim = len(self.labels) or 1
        if fam == "transformer" and (run_dir / "hf_model").exists():
            from transformers import AutoModelForSequenceClassification

            self.net = AutoModelForSequenceClassification.from_pretrained(run_dir / "hf_model")
        else:
            from safetensors.torch import load_model

            if fam == "image":
                self.adapter.spec.pretrained = False  # weights come from the checkpoint
            self.net = self.adapter.build(out_dim)
            load_model(self.net, str(run_dir / "checkpoints" / "best.safetensors"), strict=True, device="cpu")
        self.net = self.net.to(device).eval()
        self.torch = torch

    def inputs_frame(self, rows: list[Any]) -> pd.DataFrame:
        """Accept plain strings (for one text input) or dicts of column values."""
        inputs = self.meta["inputs"]
        recs = []
        for r in rows:
            if isinstance(r, str) and len(inputs) > 1 and r.lstrip().startswith("{"):
                try:  # an object typed as text, such as a golden test written on the canvas
                    r = json.loads(r)
                except json.JSONDecodeError:
                    raise ValueError("The input looks like an object but is not valid JSON.") from None
            if isinstance(r, dict):
                missing = [c for c in inputs if c not in r]
                if missing:
                    raise ValueError(f"Missing input columns: {', '.join(missing)}. This model reads {', '.join(inputs)}.")
                recs.append({c: r[c] for c in inputs})
            elif len(inputs) == 1:
                recs.append({inputs[0]: r})
            else:
                raise ValueError(f"This model reads several columns ({', '.join(inputs)}); send each row as an object.")
        return pd.DataFrame(recs)

    def raw(self, df: pd.DataFrame, batch: int = 256) -> np.ndarray:
        """Probabilities (classification: temperature-scaled; multilabel: one per label) or values in the target's units (regression)."""
        torch = self.torch
        prepared = self.adapter.prepare(df)
        n = self.adapter.size(prepared)
        outs = []
        with torch.inference_mode():
            for i in range(0, n, batch):
                idx = np.arange(i, min(n, i + batch))
                o = self.adapter.forward(self.net, self.adapter.collate(prepared, idx)).float()
                if self.task == "classification":
                    outs.append(torch.softmax(o / self.temperature, 1).cpu().numpy())
                elif self.task == "multilabel":
                    outs.append(torch.sigmoid(o).cpu().numpy())
                else:
                    v = o.squeeze(1).cpu().numpy()
                    m, s = self.y_scale or (0.0, 1.0)
                    outs.append(v * s + m)
        if not outs:
            return np.zeros((0, len(self.labels) or 1))
        return np.concatenate(outs)

    def predict(self, rows: list[Any], top_k: int = 3, threshold: float | None = None) -> list[dict]:
        return self.answers(self.raw(self.inputs_frame(rows)), top_k, threshold)

    def answers(self, p: np.ndarray, top_k: int = 3, threshold: float | None = None) -> list[dict]:
        """Turn raw() output into answers. `clarify` is true when the model is less sure than the threshold."""
        t = self.threshold if threshold is None else float(threshold)
        out = []
        for i in range(len(p)):
            if self.task == "multilabel":
                cut = self.label_threshold if threshold is None else t
                order = np.argsort(-p[i])
                got = sorted(self.labels[j] for j in order if p[i, j] >= cut)
                out.append({"label": ", ".join(got) or "(none)", "labels": got,
                            "confidence": round(float(np.maximum(p[i], 1 - p[i]).min()), 4),
                            "top": [{"label": self.labels[j], "p": round(float(p[i, j]), 4)} for j in order[:top_k]]})
            elif self.task == "classification":
                order = np.argsort(-p[i])[:top_k]
                out.append({"label": self.labels[order[0]], "confidence": round(float(p[i, order[0]]), 4), "clarify": bool(p[i, order[0]] < t),
                            "top": [{"label": self.labels[j], "p": round(float(p[i, j]), 4)} for j in order]})
            else:
                out.append({"value": float(p[i])})
        return out
