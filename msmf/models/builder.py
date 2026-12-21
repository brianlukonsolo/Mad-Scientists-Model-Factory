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


def estimate(spec: ModelSpec, in_dim: int, out_dim: int, batch: int, train_rows: int | None = None) -> dict:
    rows = layer_table(spec, in_dim, out_dim)
    trainable = sum(r["params"] for r in rows)
    units = sum(r["units"] for r in rows[1:])
    weights_mb = trainable * 16 / 1e6  # fp32 weights, gradients and two Adam moments
    acts_mb = batch * (in_dim + 4 * units) * 4 / 1e6
    total_gb = (weights_mb + acts_mb) / 1e3 + CUDA_CONTEXT_GB
    warnings = []
    if train_rows and trainable > 50 * train_rows:
        warnings.append(f"The model has {trainable / train_rows:.0f} parameters per training row, so it may memorise the data. Try fewer or narrower layers.")
    if in_dim > 50000 and rows[1]["units"] > 1024:
        warnings.append("The first layer is very large for this many input features.")
    for r in rows:
        r["shape"] = [batch, r["units"]]
    return {"layers": rows, "trainable": trainable, "memory": {"weights_mb": round(weights_mb, 1), "activations_mb": round(acts_mb, 1),
            "total_gb": round(total_gb, 2)}, "warnings": warnings}


def build(spec: ModelSpec, in_dim: int, out_dim: int):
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

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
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
