"""Export a trained run to portable files and check them against PyTorch.

    onnx        fp32 ONNX graph (opset 18) that runs in ONNX Runtime on CPU, GPU, C#, C++, JS, Java...
    onnx-int8   the same graph with dynamic INT8 weights: about 4x smaller, usually faster on CPU
    json        weights as plain JSON lists (linear and MLP models only), for engines without ONNX Runtime
    package     a zip with the model, its preprocessing files, the model card, predict.py and SHA256SUMS

Every ONNX export is checked: the largest difference in logits against PyTorch, and how often the
predicted label agrees, over up to 2,000 rows of the test set.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from ..store import read_json, write_json

OPSET = 18
PACKAGE_CHECK_ROWS = 25
PARITY_ROWS = 2000


def _wrapped(loaded):
    """A module whose inputs are the arrays a non-Python runtime can build, and whose output is logits."""
    import torch
    from torch import nn

    fam, net = loaded.meta["family"], loaded.net
    if fam == "transformer":
        class W(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, input_ids, attention_mask):
                return self.net(input_ids=input_ids, attention_mask=attention_mask).logits
        return W(), ["input_ids", "attention_mask"]
    if fam == "vector" and loaded.adapter.fspec.kind == "embeddings":
        feat = loaded.adapter.feat
        if feat.num_cols or feat.cat_cols:
            return net, ["features"]  # the encoder stays outside; documented in the bundle
        enc = feat.encoder.model

        class E(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc, self.head = enc, net

            def forward(self, input_ids, attention_mask):
                h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                m = attention_mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                return self.head(torch.nn.functional.normalize(pooled, dim=-1))
        return E(), ["input_ids", "attention_mask"]
    if fam == "textcnn":
        return net, ["input_ids"]
    if fam == "image":
        return net, ["pixel_values"]
    return net, ["features"]


def _sample_inputs(loaded, df) -> dict[str, np.ndarray]:
    """Numpy arrays in the exported graph's input format for these rows."""
    fam = loaded.meta["family"]
    a = loaded.adapter
    if fam == "vector" and a.fspec.kind == "embeddings" and not (a.feat.num_cols or a.feat.cat_cols):
        tok = a.feat.encoder.tokenizer
        enc = tok([a.feat.encoder.prefix + t for t in a.feat.text(df)], padding=True, truncation=True,
                  max_length=a.fspec.encoder_max_length, return_tensors="np")
        return {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
    prepared = a.prepare(df)
    idx = np.arange(a.size(prepared))
    batch = a.collate(prepared, idx)
    if isinstance(batch, dict):
        return {k: v.cpu().numpy() for k, v in batch.items()}
    arr = batch.cpu().numpy()
    name = {"textcnn": "input_ids", "image": "pixel_values"}.get(fam, "features")
    return {name: arr}


def _torch_logits(module, inputs: dict[str, np.ndarray]) -> np.ndarray:
    import torch

    with torch.inference_mode():
        out = module(*[torch.from_numpy(v) for v in inputs.values()])
    return out.float().cpu().numpy()


def export_onnx(loaded, out_path: Path, sample_df) -> dict:
    import torch

    module, names = _wrapped(loaded)
    module = module.cpu().float().eval()
    sample = _sample_inputs(loaded, sample_df.head(4))
    args = tuple(torch.from_numpy(v) for v in sample.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    method, err = "dynamo", None
    try:
        batch = torch.export.Dim("batch", min=1, max=4096)
        dyn: dict = {}
        for n in sample:
            dyn[n] = {0: batch}
        if "attention_mask" in names:  # token inputs: batch and sequence length both vary
            seq = torch.export.Dim("seq", min=2, max=4096)
            dyn["input_ids"] = dyn["attention_mask"] = {0: batch, 1: seq}
        prog = torch.onnx.export(module, args, input_names=names, output_names=["logits"], dynamo=True, dynamic_shapes=dyn,
                                 opset_version=OPSET, external_data=False, optimize=True)
        prog.save(str(out_path))
    except Exception as e:  # noqa: BLE001 - fall back to the TorchScript exporter
        err = f"{type(e).__name__}: {str(e)[:300]}"
        method = "torchscript"
        axes = {n: ({0: "batch", 1: "seq"} if "attention_mask" in names else {0: "batch"}) for n in names}
        axes["logits"] = {0: "batch"}
        torch.onnx.export(module, args, str(out_path), input_names=names, output_names=["logits"], dynamo=False,
                          dynamic_axes=axes, opset_version=17, do_constant_folding=True)
    return {"method": method, "dynamo_error": err, "inputs": names}


def quantize_int8(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = dst.with_suffix(".pre.onnx")
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, per_channel=True)
        pre.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 - pre-processing is optional
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True)


def parity(loaded, onnx_path: Path, df, y_true: np.ndarray | None) -> dict:
    import onnxruntime as ort

    module, _ = _wrapped(loaded)
    module = module.cpu().float().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    max_diff, agree, n = 0.0, 0, 0
    preds = []
    t_ort = 0.0
    for start in range(0, len(df), 64):
        chunk = df.iloc[start:start + 64]
        inp = _sample_inputs(loaded, chunk)
        ref = _torch_logits(module, inp)
        t0 = time.perf_counter()
        got = sess.run(["logits"], {k: inp[k] for k in names})[0]
        t_ort += time.perf_counter() - t0
        max_diff = max(max_diff, float(np.abs(got - ref).max()))
        if loaded.task == "classification":
            agree += int((got.argmax(1) == ref.argmax(1)).sum())
            preds.append(got.argmax(1))
        elif loaded.task == "multilabel":
            cut = np.log(loaded.label_threshold / (1 - loaded.label_threshold))
            agree += int(((got >= cut) == (ref >= cut)).all(1).sum())
        n += len(chunk)
    # one row at a time, for latency
    single = []
    for i in range(min(50, len(df))):
        inp = _sample_inputs(loaded, df.iloc[[i]])
        t0 = time.perf_counter()
        sess.run(["logits"], {k: inp[k] for k in names})
        single.append((time.perf_counter() - t0) * 1000)
    out = {"rows": n, "max_abs_diff": max_diff, "ms_per_row_batched": t_ort / max(n, 1) * 1000,
           "ms_single_p50": float(np.percentile(single, 50)) if single else None}
    if loaded.task != "regression" and n:
        out["label_agreement"] = agree / n
        if y_true is not None and preds:
            from sklearn.metrics import f1_score

            p = np.concatenate(preds)
            k = len(loaded.labels)
            out["macro_f1"] = float(f1_score(y_true[:n], p, average="macro", labels=range(k), zero_division=0))
    return out


def export_json_weights(loaded, path: Path) -> None:
    if loaded.meta["family"] != "vector":
        raise ValueError("JSON weights are only offered for linear and MLP models. Use ONNX for this model.")
    if loaded.adapter.spec.template == "plugin":
        raise ValueError("JSON weights are not offered for plugin networks. Use ONNX.")
    sd = {k: v.detach().cpu().float().numpy() for k, v in loaded.net.state_dict().items()}
    total = sum(v.size for v in sd.values())
    if total > 5_000_000:
        raise ValueError(f"The model has {total:,} weights, too many for JSON. Use ONNX instead.")
    layers = []
    spec = loaded.adapter.spec
    for i, layer in enumerate(spec.layers()):
        p = f"blocks.{i}."
        L = {"type": "dense", "weight": sd[p + "linear.weight"].round(7).tolist(), "bias": sd[p + "linear.bias"].round(7).tolist(),
             "activation": layer.activation, "norm": spec.norm, "residual": bool(spec.residual)}
        if spec.norm == "layer":
            L["norm_weight"], L["norm_bias"] = sd[p + "norm.weight"].tolist(), sd[p + "norm.bias"].tolist()
        elif spec.norm == "batch":
            L.update(norm_weight=sd[p + "norm.weight"].tolist(), norm_bias=sd[p + "norm.bias"].tolist(),
                     running_mean=sd[p + "norm.running_mean"].tolist(), running_var=sd[p + "norm.running_var"].tolist(), eps=1e-5)
        layers.append(L)
    layers.append({"type": "dense", "weight": sd["head.weight"].round(7).tolist(), "bias": sd["head.bias"].round(7).tolist(), "activation": None})
    path.write_text(json.dumps({"format": "msmf-dense-v1", "note": "y = activation(norm(W x + b)); W is [out, in]", "layers": layers}),
                    encoding="utf-8")


def bundle_info(loaded) -> dict:
    """Everything predict.py needs besides the ONNX file."""
    fam, a = loaded.meta["family"], loaded.adapter
    b = {"format": "msmf-bundle-v1", "family": fam, "task": loaded.task, "labels": loaded.labels, "temperature": loaded.temperature,
         "threshold": loaded.threshold, "label_threshold": loaded.label_threshold,
         "y_scale": loaded.y_scale, "inputs": loaded.meta["inputs"]}
    if fam == "vector":
        b["featurizer"] = "featurizer.json"
        b["kind"] = a.fspec.kind
        if a.fspec.kind == "embeddings":
            b["tokenizer"] = "tokenizer"
            b["max_length"] = a.fspec.encoder_max_length
            b["prefix"] = a.feat.encoder.prefix
            b["graph_includes_encoder"] = not (a.feat.num_cols or a.feat.cat_cols)
    elif fam == "textcnn":
        b.update(vocab="vocab.json", max_length=a.spec.max_length)
    elif fam == "transformer":
        b.update(tokenizer="tokenizer", max_length=a.spec.max_length)
    elif fam == "image":
        b.update(image_size=a.spec.image_size, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return b


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_export(run_dir: Path, formats: list[str], progress=None) -> dict:
    """Export a run. Writes run_dir/exports/... and exports.json; returns the export records."""
    from ..config import load_settings
    from ..data.datasets import DatasetStore
    from ..models.adapters import LoadedModel
    from ..store import Workspace

    progress = progress or (lambda *a, **k: None)
    run = read_json(run_dir / "run.json")
    if run.get("status") not in ("done", "stopped"):
        raise ValueError(f"Run {run.get('id')} is {run.get('status')}. Export a finished run.")
    progress(0, 4, "Loading the model")
    loaded = LoadedModel(run_dir, device="cpu")
    settings = load_settings(Path(run["workspace"]))
    ds = DatasetStore(Workspace(settings.workspace), settings)
    cfg = run["config"]
    frames, _ = ds.materialize(cfg["dataset_id"], cfg["fields"], cfg["split"], loaded.task)
    test = frames.get("test")
    if test is None or not len(test):
        test = frames["dev"]
    test = test.head(PARITY_ROWS).reset_index(drop=True)
    y = None
    if loaded.task == "classification":
        index = {l: i for i, l in enumerate(loaded.labels)}
        m = test[cfg["fields"]["target"]].astype(str).map(index)
        test = test[m.notna().to_numpy()].reset_index(drop=True)
        y = m.dropna().astype(int).to_numpy()

    out_dir = run_dir / "exports"
    out_dir.mkdir(exist_ok=True)
    records = read_json(out_dir / "exports.json", {})
    want = set(formats)
    if "package" in want or "onnx-int8" in want:
        want.add("onnx")
    if "onnx" in want:
        progress(1, 4, "Exporting ONNX")
        p = out_dir / "model.onnx"
        info = export_onnx(loaded, p, test)
        progress(2, 4, "Checking ONNX against PyTorch")
        records["onnx"] = {"file": "exports/model.onnx", "mb": p.stat().st_size / 1e6, "sha256": sha256(p), **info,
                           "parity": parity(loaded, p, test, y), "opset": OPSET if info["method"] == "dynamo" else 17}
    if "onnx-int8" in want:
        progress(2.5, 4, "Quantising to INT8")
        p = out_dir / "model.int8.onnx"
        quantize_int8(out_dir / "model.onnx", p)
        records["onnx-int8"] = {"file": "exports/model.int8.onnx", "mb": p.stat().st_size / 1e6, "sha256": sha256(p),
                                "parity": parity(loaded, p, test, y)}
    if "json" in want:
        p = out_dir / "weights.json"
        export_json_weights(loaded, p)
        records["json"] = {"file": "exports/weights.json", "mb": p.stat().st_size / 1e6, "sha256": sha256(p)}
    write_json(out_dir / "bundle.json", bundle_info(loaded))
    write_json(out_dir / "exports.json", records)
    from ..docs.cards import write_model_card

    write_model_card(run_dir)
    if "package" in want:
        progress(3, 4, "Building the release package")
        records["package"] = build_package(run_dir, loaded, records)
        write_json(out_dir / "exports.json", records)
        write_model_card(run_dir)
    progress(4, 4, "Done")
    return records


def build_package(run_dir: Path, loaded, records: dict) -> dict:
    from .predict_template import PREDICT_PY

    run = read_json(run_dir / "run.json")
    name = f"msmf-run-{run.get('number', 0):04d}"
    stage = run_dir / "exports" / name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    use_int8 = "onnx-int8" in records and (records["onnx-int8"]["parity"].get("label_agreement") or 0) >= 0.99
    shutil.copy2(run_dir / "exports" / "model.onnx", stage / "model.onnx")
    if use_int8:
        shutil.copy2(run_dir / "exports" / "model.int8.onnx", stage / "model.int8.onnx")
    bundle = bundle_info(loaded)
    bundle["model"] = "model.int8.onnx" if use_int8 else "model.onnx"
    fam = bundle["family"]
    if fam == "vector":
        shutil.copy2(run_dir / "featurizer.json", stage / "featurizer.json")
        if bundle.get("kind") == "embeddings":
            loaded.adapter.feat.encoder.tokenizer.save_pretrained(stage / "tokenizer")
    elif fam == "textcnn":
        shutil.copy2(run_dir / "vocab.json", stage / "vocab.json")
    elif fam == "transformer":
        tok = run_dir / "tokenizer"
        shutil.copytree(tok, stage / "tokenizer") if tok.exists() else loaded.adapter.tokenizer.save_pretrained(stage / "tokenizer")
    (stage / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (stage / "predict.py").write_text(PREDICT_PY, encoding="utf-8")
    shutil.copy2(run_dir / "MODEL_CARD.md", stage / "MODEL_CARD.md")
    shutil.copy2(run_dir / "labels.json", stage / "labels.json")
    if (run_dir / "training.json").exists():
        shutil.copy2(run_dir / "training.json", stage / "training.json")
    reqs = ["onnxruntime>=1.18", "numpy"] + (["tokenizers"] if bundle.get("tokenizer") else []) + (["pillow"] if fam == "image" else [])
    (stage / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    sums = []
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            sums.append(f"{sha256(p)}  {p.relative_to(stage).as_posix()}")
    (stage / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    zpath = run_dir / "exports" / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, f"{name}/{p.relative_to(stage).as_posix()}")
    # Prove the package works on its own: run its predict.py against the bundle on a few rows.
    check = _check_package(stage, loaded)
    shutil.rmtree(stage)
    return {"file": f"exports/{zpath.name}", "mb": zpath.stat().st_size / 1e6, "sha256": sha256(zpath), "uses_int8": use_int8,
            "self_test": check}


def _check_package(stage: Path, loaded) -> dict:
    """Load predict.py from the package folder and compare its answers with MSMF's own predictor."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("msmf_package_predict", stage / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if loaded.meta["family"] == "image":
        return {"skipped": "image packages are checked through ONNX parity"}
    model = mod.Model(stage)
    rows = []
    for name in ("test", "dev"):
        f = loaded.run_dir / "eval" / f"{name}.predictions.parquet"
        if f.exists():
            import pandas as pd

            rows = [str(x) for x in pd.read_parquet(f, columns=["input"])["input"].head(PACKAGE_CHECK_ROWS) if x is not None]
            break
    if len(loaded.meta["inputs"]) != 1 or not rows:
        return {"skipped": "needs single-column text inputs to self-test"}
    ours = loaded.predict(rows, top_k=1)
    theirs = model.predict(rows)
    if loaded.task != "regression":
        agree = sum(a["label"] == b["label"] for a, b in zip(ours, theirs))
        return {"rows": len(rows), "label_agreement": agree / len(rows)}
    diff = max(abs(a["value"] - b["value"]) for a, b in zip(ours, theirs))
    return {"rows": len(rows), "max_abs_diff": diff}
