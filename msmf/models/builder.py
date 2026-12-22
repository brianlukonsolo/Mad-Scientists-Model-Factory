"""Turn a ModelSpec into a layer table (no torch needed) or a PyTorch module."""

from __future__ import annotations

from .spec import ModelSpec

CUDA_CONTEXT_GB = 0.45


def layer_table(spec: ModelSpec, in_dim: int, out_dim: int) -> list[dict]:
    """One row per layer with sizes and parameter counts, for the to-scale stack."""
    rows = [{"name": "Input", "kind": "input", "units": in_dim, "params": 0, "shape": [None, in_dim]}]
    prev = in_dim
    for i, layer in enumerate(spec.layers(), start=1):
        norm = 2 * layer.units if spec.norm in ("layer", "batch") else 0
        params = prev * layer.units + layer.units + norm
        rows.append({"name": f"Layer {i}", "kind": "hidden", "units": layer.units, "activation": layer.activation,
                     "dropout": layer.dropout, "norm": spec.norm, "residual": bool(spec.residual and prev == layer.units),
                     "params": params, "shape": [None, layer.units]})
        prev = layer.units
    rows.append({"name": "Output", "kind": "output", "units": out_dim, "params": prev * out_dim + out_dim, "shape": [None, out_dim]})
    return rows


# Parameter counts and shapes of the pretrained models offered in the palette (approximate, in millions).
KNOWN_ENCODERS = {
    "sentence-transformers/all-MiniLM-L6-v2": (22.7, 384, 6), "sentence-transformers/all-MiniLM-L12-v2": (33.4, 384, 12),
    "BAAI/bge-small-en-v1.5": (33.4, 384, 12), "intfloat/e5-small-v2": (33.4, 384, 12), "thenlper/gte-small": (33.4, 384, 12),
    "jhu-clsp/ettin-encoder-17m": (17.0, 256, 7), "jhu-clsp/ettin-encoder-32m": (32.0, 384, 10), "jhu-clsp/ettin-encoder-68m": (68.0, 512, 19),
    "jhu-clsp/ettin-encoder-150m": (150.0, 768, 22), "answerdotai/ModernBERT-base": (149.0, 768, 22),
    "microsoft/deberta-v3-small": (141.0, 768, 6), "distilbert-base-uncased": (66.4, 768, 6), "bert-base-uncased": (109.5, 768, 12),
    "roberta-base": (124.6, 768, 12), "sentence-transformers/all-mpnet-base-v2": (109.5, 768, 12),
}
KNOWN_BACKBONES = {"resnet18": (11.2, 512), "resnet50": (23.5, 2048), "efficientnet_b0": (4.0, 1280), "convnext_tiny": (27.8, 768),
                   "mobilenet_v3_small": (0.9, 1024)}


def family_table(spec: ModelSpec, in_dim: int, out_dim: int) -> tuple[list[dict], bool]:
    """Layer rows for any template, and whether the counts are exact."""
    t = spec.template
    if t in ("linear", "mlp"):
        return layer_table(spec, in_dim, out_dim), True
    if t == "textcnn":
        V, E, F, K = spec.vocab_size, spec.embed_dim, spec.filters, spec.kernel_sizes
        rows = [{"name": "Input (word ids)", "kind": "input", "units": spec.max_length, "params": 0},
                {"name": "Word embeddings", "kind": "hidden", "units": E, "params": V * E}]
        rows += [{"name": f"Conv width {k}", "kind": "hidden", "units": F, "params": E * F * k + F} for k in K]
        rows.append({"name": "Output", "kind": "output", "units": out_dim, "params": F * len(K) * out_dim + out_dim})
        return rows, False
    if t == "transformer":
        m, hidden, layers = KNOWN_ENCODERS.get(spec.base_model, (110.0, 768, 12))
        per = int(m * 1e6 / (layers + 1))
        rows = [{"name": "Input (tokens)", "kind": "input", "units": spec.max_length, "params": 0},
                {"name": "Token embeddings", "kind": "hidden", "units": hidden, "params": per}]
        rows += [{"name": f"Encoder layer {i + 1}" + (" (frozen)" if i < spec.freeze_layers else ""), "kind": "hidden", "units": hidden,
                  "params": per} for i in range(layers)]
        rows.append({"name": "Output", "kind": "output", "units": out_dim, "params": hidden * out_dim + out_dim})
        return rows, spec.base_model in KNOWN_ENCODERS
    m, feat = KNOWN_BACKBONES.get(spec.backbone, (11.2, 512))
    rows = [{"name": f"Input ({spec.image_size}x{spec.image_size} RGB)", "kind": "input", "units": spec.image_size, "params": 0},
            {"name": f"{spec.backbone} backbone" + (" (frozen)" if spec.freeze_backbone else ""), "kind": "hidden", "units": feat,
             "params": int(m * 1e6)},
            {"name": "Output", "kind": "output", "units": out_dim, "params": feat * out_dim + out_dim}]
    return rows, True


def estimate(spec: ModelSpec, in_dim: int, out_dim: int, batch: int, train_rows: int | None = None) -> dict:
    if spec.template not in ("linear", "mlp", "plugin"):
        return _estimate_pretrained(spec, in_dim, out_dim, batch, train_rows)
    rows = layer_table(spec, in_dim, out_dim)
    trainable = sum(r["params"] for r in rows)
    units = sum(r["units"] for r in rows[1:])
    weights_mb = trainable * 16 / 1e6  # fp32 weights, gradients and two Adam moments
    acts_mb = batch * (in_dim + 4 * units) * 4 / 1e6
    total_gb = (weights_mb + acts_mb) / 1e3 + CUDA_CONTEXT_GB
    warnings = []
    if spec.template == "plugin":
        # Sizing it means running its code, which the API process never does. Better no number than a wrong one.
        rows[1].update(name=f"Plugin {spec.plugin or '(none chosen)'}", params=0)
        return {"layers": rows, "trainable": None, "memory": None,
                "warnings": ["The size of a plugin network is known after Check shapes (msmf_estimate with dry_run=true) or a training run."]}
    if train_rows and trainable > 50 * train_rows:
        warnings.append(f"The model has {trainable / train_rows:.0f} parameters per training row, so it may memorise the data. Try fewer or narrower layers.")
    if in_dim > 50000 and rows[1]["units"] > 1024:
        warnings.append("The first layer is very large for this many input features.")
    for r in rows:
        r["shape"] = [batch, r["units"]]
    return {"layers": rows, "trainable": trainable, "memory": {"weights_mb": round(weights_mb, 1), "activations_mb": round(acts_mb, 1),
            "total_gb": round(total_gb, 2)}, "warnings": warnings}


def _estimate_pretrained(spec: ModelSpec, in_dim: int, out_dim: int, batch: int, train_rows: int | None) -> dict:
    rows, exact = family_table(spec, in_dim, out_dim)
    total = sum(r["params"] for r in rows)
    frozen = 0
    if spec.template == "transformer" and spec.freeze_layers:
        frozen = sum(r["params"] for r in rows[1:2 + spec.freeze_layers])
    if spec.template == "image" and spec.freeze_backbone:
        frozen = rows[1]["params"]
    trainable = total - frozen
    weights_mb = (trainable * 16 + frozen * 4) / 1e6
    if spec.template == "transformer":
        hidden, layers = rows[1]["units"], len(rows) - 3
        acts_mb = batch * spec.max_length * hidden * layers * 34 / 1e6  # bf16 activations kept for backward
    elif spec.template == "image":
        acts_mb = batch * spec.image_size ** 2 * {"resnet18": 0.09, "resnet50": 0.33, "efficientnet_b0": 0.35, "convnext_tiny": 0.30,
                                                  "mobilenet_v3_small": 0.06}.get(spec.backbone, 0.2) / 1e3 * 4
    else:
        acts_mb = batch * spec.max_length * (spec.embed_dim + spec.filters * len(spec.kernel_sizes)) * 8 / 1e6
    warnings = []
    if spec.template == "transformer" and train_rows and train_rows < 200:
        warnings.append("Fine-tuning a transformer on fewer than 200 rows is unstable. Try sentence embeddings with a linear head first.")
    if spec.template == "textcnn" and train_rows and train_rows < 2000:
        warnings.append("A Text CNN learns its word embeddings from scratch and needs a few thousand rows. "
                        "With less data, sentence embeddings usually do better.")
    for r in rows:
        r["shape"] = [batch, r["units"]]
    return {"layers": rows, "trainable": trainable, "frozen": frozen, "exact": exact,
            "memory": {"weights_mb": round(weights_mb, 1), "activations_mb": round(acts_mb, 1),
                       "total_gb": round((weights_mb + acts_mb) / 1e3 + CUDA_CONTEXT_GB, 2)}, "warnings": warnings}


def build(spec: ModelSpec, in_dim: int, out_dim: int, plugin_file=None):
    if spec.template == "plugin":
        from .. import plugins

        return plugins.build_network(plugin_file or plugins.find(spec.plugin), in_dim, out_dim, spec.plugin_options)
    import torch
    from torch import nn

    acts = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}

    class Block(nn.Module):
        def __init__(self, d_in: int, layer):
            super().__init__()
            self.linear = nn.Linear(d_in, layer.units)
            self.norm = (nn.LayerNorm(layer.units) if spec.norm == "layer" else nn.BatchNorm1d(layer.units) if spec.norm == "batch" else nn.Identity())
            self.act = acts[layer.activation]()
            self.drop = nn.Dropout(layer.dropout)
            self.residual = bool(spec.residual and d_in == layer.units)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.drop(self.act(self.norm(self.linear(x))))
            return x + y if self.residual else y

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            blocks, prev = [], in_dim
            for layer in spec.layers():
                blocks.append(Block(prev, layer))
                prev = layer.units
            self.blocks = nn.ModuleList(blocks)
            self.head = nn.Linear(prev, out_dim)

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.head(x)

    return Net()
