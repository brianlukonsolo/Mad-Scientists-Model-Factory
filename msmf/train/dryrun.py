"""Dry run: build the model, push 20 random batches through it and time them.

Runs as a subprocess (python -m msmf.train.dryrun) so the API process never holds a CUDA context.
Reads a JSON request on stdin and prints a JSON result.
"""

from __future__ import annotations

import json
import sys
import time

from ..models.builder import build
from ..models.spec import ModelSpec


def main() -> None:
    req = json.loads(sys.stdin.read())
    import torch

    spec = ModelSpec(**req["model"])
    in_dim, out_dim, batch = int(req["in_dim"]), int(req["out_dim"]), int(req["batch"])
    want = req.get("device", "auto")
    dev = torch.device("cuda" if torch.cuda.is_available() and want in ("auto", "cuda") else "cpu")
    model = build(spec, in_dim, out_dim).to(dev)
    shapes = []
    hooks = [m.register_forward_hook(lambda mod, i, o, n=name: shapes.append({"layer": n, "out": list(o.shape)}))
             for name, m in [(f"Layer {i + 1}", b) for i, b in enumerate(model.blocks)] + [("Output", model.head)]]
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch, in_dim, device=dev)
    y = torch.randint(0, max(out_dim, 1), (batch,), device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        loss = torch.nn.functional.cross_entropy(out.float(), y) if out_dim > 1 else out.float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    step()
    for h in hooks:
        h.remove()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1000
    peak = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else None
    print(json.dumps({"ok": True, "device": dev.type, "ms_per_batch": ms, "peak_mb": peak, "shapes": shapes,
                      "trainable": sum(p.numel() for p in model.parameters())}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # report the failure as JSON for the UI
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
