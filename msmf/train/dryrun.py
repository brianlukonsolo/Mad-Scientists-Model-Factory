"""Dry run: build the real network, push a few random batches through it and time them.

Runs as a subprocess (python -m msmf.train.dryrun) so the API process never holds a CUDA context.
Reads a JSON request on stdin and prints a JSON result. Pretrained models are downloaded on first use.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from ..models.adapters import ImageAdapter, TextCNNAdapter, family
from ..models.builder import build
from ..models.spec import FeatureSpec, ModelSpec


def make(spec: ModelSpec, in_dim: int, out_dim: int, batch: int, dev, plugin_file: str | None = None):
    """The network, a function that returns one random input batch for it, and its forward call."""
    import torch

    fam = family(spec.template)
    if fam == "vector":
        return build(spec, in_dim, out_dim, Path(plugin_file) if plugin_file else None), (lambda: torch.randn(batch, in_dim, device=dev)), (lambda n, x: n(x))
    if fam == "textcnn":
        a = TextCNNAdapter(spec, FeatureSpec(), ["text"], [{"name": "text", "kind": "text"}], "cpu")
        a.vocab = {f"w{i}": i + 2 for i in range(spec.vocab_size - 2)}
        return a.build(out_dim), (lambda: torch.randint(0, spec.vocab_size, (batch, spec.max_length), device=dev)), (lambda n, x: n(x))
    if fam == "transformer":
        from transformers import AutoModelForSequenceClassification

        net = AutoModelForSequenceClassification.from_pretrained(spec.base_model, num_labels=out_dim, ignore_mismatched_sizes=True)
        L = spec.max_length

        def batch_fn():
            return {"input_ids": torch.randint(1000, 2000, (batch, L), device=dev),
                    "attention_mask": torch.ones(batch, L, dtype=torch.long, device=dev)}
        return net, batch_fn, (lambda n, x: n(**x).logits)
    a = ImageAdapter(spec, FeatureSpec(), ["image"], [{"name": "image", "kind": "image"}], "cpu")
    s = spec.image_size
    return a.build(out_dim), (lambda: torch.randn(batch, 3, s, s, device=dev)), (lambda n, x: n(x))


def main() -> None:
    req = json.loads(sys.stdin.read())
    import torch

    spec = ModelSpec(**req["model"])
    in_dim, out_dim, batch = int(req["in_dim"]), int(req["out_dim"]), int(req["batch"])
    want = req.get("device", "auto")
    dev = torch.device("cuda" if torch.cuda.is_available() and want in ("auto", "cuda") else "cpu")
    model, batch_fn, fwd = make(spec, in_dim, out_dim, batch, dev, req.get("plugin_file"))
    model = model.to(dev)
    shapes: list[dict] = []
    hooks = []
    if hasattr(model, "blocks"):
        hooks = [m.register_forward_hook(lambda mod, i, o, n=name: shapes.append({"layer": n, "out": list(o.shape)}))
                 for name, m in [(f"Layer {i + 1}", b) for i, b in enumerate(model.blocks)] + [("Output", model.head)]]
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    x = batch_fn()
    y = torch.randint(0, max(out_dim, 1), (batch,), device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = fwd(model, x)
        loss = torch.nn.functional.cross_entropy(out.float(), y) if out_dim > 1 else out.float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return out

    out = step()
    for h in hooks:
        h.remove()
    if not shapes:
        shapes = [{"layer": "Output", "out": list(out.shape)}]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    n = 20 if family(spec.template) in ("vector", "textcnn") else 8
    t0 = time.perf_counter()
    for _ in range(n):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    peak = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else None
    print(json.dumps({"ok": True, "device": dev.type, "ms_per_batch": ms, "peak_mb": peak, "shapes": shapes,
                      "trainable": sum(p.numel() for p in params), "total_params": sum(p.numel() for p in model.parameters())}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - report any failure as JSON for the UI
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
