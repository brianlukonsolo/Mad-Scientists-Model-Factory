"""Training worker. Runs in its own process: python -m msmf.train.worker --run <run folder>

It reads run.json, trains, calibrates, evaluates every split, runs golden tests and gates, writes the model
card, and writes events to metrics.jsonl as it goes. A file named STOP in the run folder asks it to stop
after the current step. After every epoch the whole training state is saved, so a stopped or interrupted run
can resume from its last completed epoch. If the GPU runs out of memory it halves the batch size and starts again (3 times).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_settings
from ..data.datasets import DataError, DatasetStore, infer_task
from ..data.io import parse_labels
from ..eval.metrics import classification_report, latency, multilabel_report, regression_report
from ..eval.quality import ece, evaluate_gates, fit_temperature, majority_baseline, mean_baseline, run_golden, softmax
from ..models.adapters import LoadedModel, make_adapter
from ..models.spec import PipelineConfig
from ..store import Workspace, now_iso, read_json, write_json
from ..system import gpu_info


class Stopped(Exception):
    pass


class OutOfTime(Exception):
    pass


class Events:
    def __init__(self, path: Path):
        self._f = open(path, "a", encoding="utf-8")  # noqa: SIM115 - open for the whole run
        self._lock = threading.Lock()

    def emit(self, type_: str, **data) -> None:
        line = json.dumps({"type": type_, "t": round(time.time(), 3), **data}, default=float)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()


def update_run(run_dir: Path, **changes) -> dict:
    run = read_json(run_dir / "run.json", {})
    run.update(changes)
    write_json(run_dir / "run.json", run)
    return run


def gpu_monitor(ev: Events, stop: threading.Event) -> None:
    while not stop.wait(2.0):
        g = gpu_info()
        if g:
            ev.emit("gpu", **g)


def seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(run_dir: Path) -> None:
    run_info = read_json(run_dir / "run.json")
    cfg = PipelineConfig(**run_info["config"])
    ev = Events(run_dir / "metrics.jsonl")
    started = time.time()
    update_run(run_dir, status="running", started=now_iso(), pid=os.getpid())
    ev.emit("status", status="running")
    monitor_stop = threading.Event()
    status, error = "done", None
    try:
        status = _train_and_evaluate(run_dir, cfg, ev, monitor_stop, started)
    except DataError as e:
        status, error = "failed", str(e)
    except Exception as e:  # noqa: BLE001 - every failure must reach the UI and the agent
        import torch

        if isinstance(e, torch.cuda.OutOfMemoryError):
            b = cfg.train.batch_size
            error = (f"The GPU ran out of memory even after halving the batch size from {b}. Use a smaller model, "
                     "a shorter max_length, or batch size 8, or free GPU memory used by other programs.")
        else:
            error = f"{type(e).__name__}: {e}"
        status = "failed"
        (run_dir / "logs").mkdir(exist_ok=True)
        with open(run_dir / "logs" / "error.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
    finally:
        monitor_stop.set()
    seconds = round(time.time() - started, 1)
    update_run(run_dir, status=status, finished=now_iso(), seconds=round(seconds + float(run_info.get("seconds") or 0), 1) if
               run_info.get("resume") else seconds, error=error, resume=False, phase=None)
    ev.emit("status", status=status, error=error, seconds=seconds)
    try:
        from ..docs.cards import write_model_card

        write_model_card(run_dir)
    except Exception:  # noqa: BLE001 - the card is a nicety; never fail the run for it
        (run_dir / "logs").mkdir(exist_ok=True)
        (run_dir / "logs" / "card_error.txt").write_text(traceback.format_exc(), encoding="utf-8")


def _train_and_evaluate(run_dir: Path, cfg: PipelineConfig, ev: Events, monitor_stop: threading.Event, started: float) -> str:
    run_info = read_json(run_dir / "run.json")
    settings = load_settings(Path(run_info["workspace"]))
    ws = Workspace(settings.workspace)
    ds = DatasetStore(ws, settings)
    if not cfg.dataset_id:
        raise DataError("Choose a dataset first (pipeline field dataset_id).")
    manifest = ds.get(cfg.dataset_id)
    f = cfg.fields
    if not f.target or not f.inputs:
        raise DataError("Choose the input columns and the column to predict (fields.inputs and fields.target).")

    ev.emit("phase", text="Loading data")
    base = ds.load(cfg.dataset_id, manifest["profile_split"])
    if f.target not in base.columns:
        raise DataError(f"Column {f.target} is not in dataset {cfg.dataset_id}.")
    task = f.task if f.task != "auto" else infer_task(base[f.target])
    frames, notes = ds.materialize(cfg.dataset_id, f.model_dump(), cfg.split.model_dump(), task)
    for n in notes:
        ev.emit("note", text=n)

    target = f.target
    if task == "classification":
        labels = sorted(frames["train"][target].astype(str).unique().tolist())
        index = {l: i for i, l in enumerate(labels)}
        Y = {}
        for k, df in list(frames.items()):
            yk = df[target].astype(str).map(index)
            keep = yk.notna().to_numpy()
            if not keep.all():
                ev.emit("note", text=f"Ignored {int((~keep).sum()):,} {k} rows whose label never appears in training.")
                frames[k] = df[keep].reset_index(drop=True)
                yk = yk[keep]
            Y[k] = np.array(yk.astype(int).to_numpy(), dtype=np.int64)
        out_dim = len(labels)
        y_scale = None
        if out_dim < 2:
            raise DataError(f"The training data has only one value in {target}, so there is nothing to learn.")
    elif task == "multilabel":
        sets = {k: df[target].map(parse_labels) for k, df in frames.items()}
        labels = sorted({x for row in sets["train"] for x in row})
        if not labels:
            raise DataError(f"No labels were found in {target}. Multi-label cells hold a JSON list or labels separated by | ; or a comma.")
        index = {l: i for i, l in enumerate(labels)}
        out_dim, y_scale, Y = len(labels), None, {}
        for k, rows in sets.items():
            m = np.zeros((len(rows), out_dim), np.float32)
            unknown = 0
            for i, row in enumerate(rows):
                for x in row:
                    if x in index:
                        m[i, index[x]] = 1
                    else:
                        unknown += 1
            if unknown:
                ev.emit("note", text=f"Ignored {unknown:,} {k} labels that never appear in training.")
            Y[k] = m
    else:
        labels = []
        ytr = pd.to_numeric(frames["train"][target], errors="coerce")
        mean, std = float(ytr.mean()), float(ytr.std() or 1.0)
        y_scale = (mean, std)
        Y = {}
        for k, df in list(frames.items()):
            yk = pd.to_numeric(df[target], errors="coerce")
            keep = yk.notna().to_numpy()
            frames[k] = df[keep].reset_index(drop=True)
            Y[k] = np.array((yk[keep].to_numpy(np.float64) - mean) / std, dtype=np.float32)
        out_dim = 1
    if len(frames["train"]) < 2 or len(frames["dev"]) < 1:
        raise DataError("There are too few rows to train: need at least 2 training rows and 1 dev row.")

    import torch
    from torch import nn

    seed_all(cfg.train.seed)
    want = cfg.train.device
    use_cuda = torch.cuda.is_available() and want in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    if want == "cuda" and not use_cuda:
        ev.emit("note", text="CUDA is not available, so training runs on the CPU.")
    if use_cuda:
        threading.Thread(target=gpu_monitor, args=(ev, monitor_stop), daemon=True).start()

    ev.emit("phase", text="Preparing inputs")
    adapter = make_adapter(cfg.model, cfg.features, f.inputs, manifest["columns"], device.type)
    cache = ws.root / "cache" / "embeddings"
    adapter.fit(frames["train"], cache)
    if cfg.features.kind == "embeddings" and adapter.family == "vector":
        ev.emit("phase", text=f"Embedding text with {cfg.features.encoder.split('/')[-1]}")
    if cfg.model.template == "plugin":
        from ..plugins import copy_into_run

        adapter.plugin_file = run_dir / "plugin.py" if (run_dir / "plugin.py").exists() else copy_into_run(cfg.model.plugin, run_dir, ws)
    X = {k: adapter.prepare(df, cache) for k, df in frames.items()}
    adapter.save(run_dir)
    write_json(run_dir / "model.json", adapter.meta())
    label_file = {"task": task, "labels": labels, "y_scale": y_scale, "target": target, "temperature": 1.0,
                  "threshold": cfg.evaluate.threshold, "label_threshold": cfg.evaluate.label_threshold}
    write_json(run_dir / "labels.json", label_file)

    processor = torch.cuda.get_device_name(0) if use_cuda else (platform.processor() or "CPU")
    amp = use_cuda and cfg.train.precision == "auto" and torch.cuda.is_bf16_supported()
    n_train = adapter.size(X["train"])
    ckpt = run_dir / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    from safetensors.torch import load_model, save_model

    stop_file = run_dir / "STOP"
    deadline = started + cfg.train.max_minutes * 60 if cfg.train.max_minutes else None
    B = cfg.train.batch_size
    if run_info.get("resume") and (ckpt / "state.pt").exists():
        B = int(torch.load(ckpt / "state.pt", map_location="cpu", weights_only=True)["batch"])
    history: list[dict] = []
    for attempt in range(4):
        try:
            model, history, best_epoch, trainable, stopped = _fit(
                cfg, adapter, X, Y, task, out_dim, B, device, amp, ev, run_dir, ckpt, save_model, stop_file, deadline, started,
                processor, labels, nn, torch)
            break
        except torch.cuda.OutOfMemoryError:
            if attempt == 3 or B <= 1:
                raise
            (ckpt / "state.pt").unlink(missing_ok=True)
            torch.cuda.empty_cache()
            B = max(1, B // 2)
            ev.emit("note", text=f"The GPU ran out of memory. Starting again with batch size {B}.")
            history = []
    if best_epoch == 0 and not (ckpt / "best.safetensors").exists():
        return "stopped"

    ev.emit("phase", text="Evaluating")
    update_run(run_dir, phase="evaluating")
    load_model(model, str(ckpt / "best.safetensors"), device=str(device))
    model.eval()
    if adapter.family == "transformer":
        adapter.save_model(model, run_dir)

    def logits_of(prepared, bs: int = 256) -> np.ndarray:
        n = adapter.size(prepared)
        outs = []
        with torch.inference_mode():
            for i in range(0, n, bs):
                idx = np.arange(i, min(n, i + bs))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    o = adapter.forward(model, adapter.collate(prepared, idx))
                outs.append(o.float().cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, out_dim), np.float32)

    raw = {k: logits_of(X[k]) for k in X if k != "train" and adapter.size(X[k])}
    temperature = 1.0
    calib = None
    if task == "classification" and cfg.evaluate.calibrate and "dev" in raw:
        temperature = fit_temperature(raw["dev"], Y["dev"])
        calib = {"temperature": temperature, "dev_ece_before": ece(softmax(raw["dev"]), Y["dev"]),
                 "dev_ece_after": ece(softmax(raw["dev"], temperature), Y["dev"])}
        ev.emit("note", text=f"Calibrated with temperature {temperature:.2f}: dev ECE {calib['dev_ece_before']:.3f} to {calib['dev_ece_after']:.3f}.")
        write_json(run_dir / "labels.json", {**label_file, "temperature": temperature})

    evdir = run_dir / "eval"
    evdir.mkdir(exist_ok=True)
    reports = {}
    text_cols = [c for c in f.inputs if c in frames["train"].columns]
    for name, z in raw.items():
        df = frames[name]
        texts = df[text_cols].astype(str).agg(" | ".join, axis=1).tolist() if text_cols else None
        slices = df[f.slice].astype(str).to_numpy() if f.slice and f.slice in df.columns else None
        if task == "classification":
            p = softmax(z, temperature)
            rep = classification_report(Y[name], p, labels, slices, texts, cfg.evaluate.threshold, seed=cfg.train.seed)
            if calib:
                rep["calibration"]["ece_uncalibrated"] = ece(softmax(z), Y[name], bins=10)
                rep["calibration"]["temperature"] = temperature
            rep["baseline"] = majority_baseline(Y["train"], Y[name], out_dim)
            order = np.argsort(-p, axis=1)
            pred_df = pd.DataFrame({"row": np.arange(len(df)), "input": texts if texts else "", "true": [labels[i] for i in Y[name]],
                                    "pred": [labels[i] for i in order[:, 0]], "confidence": p.max(1),
                                    "second": [labels[i] for i in order[:, 1]] if out_dim > 1 else None})
        elif task == "multilabel":
            p = 1 / (1 + np.exp(-np.clip(z.astype(np.float64), -60, 60)))
            cut = cfg.evaluate.label_threshold
            rep = multilabel_report(Y[name], p, labels, slices, texts, cut, seed=cfg.train.seed)
            common = (Y["train"].mean(0) >= 0.5)[None, :].repeat(len(df), 0)
            rep["baseline"] = {"name": "always the labels most rows carry", "accuracy": float((common == (Y[name] > 0)).all(1).mean()),
                               "micro_f1": float(2 * (common & (Y[name] > 0)).sum() / max(common.sum() + Y[name].sum(), 1))}
            pred_df = multilabel_frame(p, Y[name], labels, cut, texts)
        else:
            m, s = y_scale
            yt, yp = Y[name] * s + m, z.squeeze(1) * s + m
            rep = regression_report(yt, yp, slices, texts, seed=cfg.train.seed)
            rep["baseline"] = mean_baseline(Y["train"] * s + m, yt)
            pred_df = pd.DataFrame({"row": np.arange(len(df)), "input": texts if texts else "", "true": yt, "pred": yp})
        if slices is not None:
            pred_df["slice"] = slices
        pred_df["src_split"], pred_df["src_row"] = df["_split"].to_numpy(), df["_row"].to_numpy()
        pred_df.to_parquet(evdir / f"{name}.predictions.parquet", index=False)
        rep["set"] = name
        write_json(evdir / f"{name}.json", rep)
        reports[name] = rep
        ev.emit("eval", set=name, summary=_short(rep))

    # Latency for one row at a time, including input preparation.
    lat = {}
    sample = frames.get("test", frames["dev"]).head(120)
    if len(sample):
        cpu_adapter = copy.copy(adapter)
        cpu_model = copy.deepcopy(model).cpu().float().eval()
        for dev_name, net, dev in (("cpu", cpu_model, "cpu"), ("cuda", model, device.type)):
            if dev_name == "cuda" and device.type != "cuda":
                continue
            a = cpu_adapter if dev_name == "cpu" else adapter
            a.device = dev
            if getattr(a, "feat", None) is not None and getattr(a.feat, "encoder", None) is not None:
                a.feat.encoder.device = dev
                a.feat.encoder.model.to(dev)
            times = []
            with torch.inference_mode():
                for i in range(len(sample)):
                    t0 = time.perf_counter()
                    prep = a.prepare(sample.iloc[[i]])
                    a.forward(net, a.collate(prep, np.array([0])))
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
            lat[dev_name] = latency(times[5:] if len(times) > 10 else times)
        adapter.device = device.type
        if getattr(adapter, "feat", None) is not None and getattr(adapter.feat, "encoder", None) is not None:
            adapter.feat.encoder.device = device.type
            adapter.feat.encoder.model.to(device.type)
        del cpu_model
    write_json(evdir / "latency.json", lat)

    # Golden tests and gates.
    golden = {}
    cases = [c.model_dump() for c in cfg.evaluate.golden]
    if cases:
        ev.emit("phase", text="Running golden tests")
        loaded = LoadedModel(run_dir, device="cpu")
        golden = run_golden(cases, lambda rows: loaded.predict(rows, top_k=1), task)
        write_json(evdir / "golden.json", golden)
        ev.emit("note", text=f"Golden tests: {golden['passed']} of {golden['n']} passed.")
    gates = evaluate_gates([g.model_dump() for g in cfg.evaluate.gates], reports, lat, golden)
    if cfg.evaluate.gates:
        ev.emit("note", text="All gates passed." if gates["passed"] else
                "Gates failed: " + "; ".join(r["text"] for r in gates["results"] if not r["passed"]))

    summary = {"task": task, "family": adapter.family, "best_epoch": best_epoch, "epochs_run": len(history), "trainable": trainable,
               "in_dim": adapter.in_dim(), "out_dim": out_dim, "device": device.type, "processor": processor, "stopped": stopped,
               "batch_size": B, "sets": {k: _short(v) for k, v in reports.items()}, "latency": lat, "calibration": calib,
               "gates": gates, "golden": {k: golden[k] for k in ("n", "passed", "pass_rate")} if golden else None}
    update_run(run_dir, summary=summary)
    write_json(run_dir / "training.json", {
        "model": cfg.name, "template": cfg.model.template, "family": adapter.family, "adapter": adapter.describe(),
        "hidden": [l.units for l in cfg.model.layers()], "device": device.type, "processor": processor, "seed": cfg.train.seed,
        "lr": cfg.train.lr, "batch": B, "epochs": len(history), "rows": n_train, "dev_rows": adapter.size(X["dev"]), "labels": labels,
        "params": trainable, "history": history, "versions": _versions()})
    return "stopped" if stopped else "done"


def multilabel_frame(p: np.ndarray, y: np.ndarray | None, labels: list[str], cut: float, texts) -> pd.DataFrame:
    """Predictions as rows; label sets are sorted JSON lists so equal sets compare equal."""
    def names(row) -> str:
        return json.dumps([labels[j] for j in np.where(row)[0]], ensure_ascii=False)

    out = pd.DataFrame({"row": np.arange(len(p)), "input": texts if texts else "", "pred": [names(r) for r in p >= cut],
                        "confidence": np.maximum(p, 1 - p).min(1)})
    if y is not None:
        out.insert(2, "true", [names(r) for r in y > 0])
    return out


def _fit(cfg, adapter, X, Y, task, out_dim, B, device, amp, ev, run_dir, ckpt, save_model, stop_file, deadline, started,
         processor, labels, nn, torch):
    seed_all(cfg.train.seed)
    model = adapter.build(out_dim).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_train = adapter.size(X["train"])
    ev.emit("model", layers=adapter.layers(out_dim, model), trainable=trainable, in_dim=adapter.in_dim(), out_dim=out_dim,
            device=device.type, processor=processor, precision="bf16" if amp else "fp32", task=task, labels=labels,
            rows={k: int(adapter.size(v)) for k, v in X.items()}, features=adapter.describe(), batch=B)
    steps_per_epoch = max(1, math.ceil(n_train / B))
    total_steps = steps_per_epoch * cfg.train.epochs
    warm = max(1, int(cfg.train.warmup * total_steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    if task == "multilabel":
        weight = None
        if cfg.train.class_weights == "balanced":
            pos = Y["train"].sum(0)
            weight = torch.tensor(np.clip((n_train - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float32, device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    elif task == "classification":
        weight = None
        if cfg.train.class_weights == "balanced":
            counts = np.bincount(Y["train"], minlength=out_dim).astype(np.float64)
            w = n_train / (out_dim * np.maximum(counts, 1))
            w = np.clip(w / w.mean(), 0.1, 10)
            weight = torch.tensor(w, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.train.label_smoothing)
    else:
        loss_fn = nn.MSELoss()

    def dev_metrics() -> dict:
        n = adapter.size(X["dev"])
        outs = []
        model.eval()
        with torch.inference_mode():
            for i in range(0, n, 512):
                idx = np.arange(i, min(n, i + 512))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    outs.append(adapter.forward(model, adapter.collate(X["dev"], idx)).float().cpu())
        z = torch.cat(outs) if outs else torch.zeros((0, out_dim))
        y = Y["dev"]
        if task == "classification":
            from sklearn.metrics import f1_score

            loss = float(nn.functional.cross_entropy(z, torch.from_numpy(y)).item()) if len(y) else 0.0
            pred = z.argmax(1).numpy()
            return {"dev_loss": loss, "dev_acc": float((pred == y).mean()),
                    "dev_f1": float(f1_score(y, pred, average="macro", labels=range(out_dim), zero_division=0))}
        if task == "multilabel":
            from sklearn.metrics import f1_score

            pred, yb = torch.sigmoid(z).numpy() >= cfg.evaluate.label_threshold, y > 0
            return {"dev_loss": float(nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(y)).item()),
                    "dev_acc": float((pred == yb).all(1).mean()), "dev_f1": float(f1_score(yb, pred, average="macro", zero_division=0))}
        p = z.squeeze(1).numpy()
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        return {"dev_loss": rmse ** 2, "dev_rmse": rmse}

    ev.emit("phase", text="Training")
    ev.emit("plan", epochs=cfg.train.epochs, steps_per_epoch=steps_per_epoch, batch=B, train_rows=n_train)
    rng = np.random.default_rng(cfg.train.seed)
    history, best_score, best_epoch, bad = [], -float("inf"), 0, 0
    step, stopped, keep_state, first = 0, False, False, 1
    state_file = ckpt / "state.pt"
    if (read_json(run_dir / "run.json") or {}).get("resume") and state_file.exists():
        saved = torch.load(state_file, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        history, best_score, best_epoch, bad, step = saved["history"], saved["best_score"], saved["best_epoch"], saved["bad"], saved["step"]
        rng.bit_generator.state = json.loads(saved["rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        sched.last_epoch = step  # the schedule may be longer now, so it is recomputed from the step count
        for g, base in zip(opt.param_groups, sched.base_lrs):
            g["lr"] = base * sched.lr_lambdas[0](step)
        first = len(history) + 1
        if cfg.train.epochs > saved["epochs"]:
            bad = 0  # more epochs were asked for, so patience starts again
        ev.emit("note", text=f"Resumed after epoch {len(history)}.")

    def save_state() -> None:
        tmp = ckpt / "state.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "history": history, "best_score": best_score, "best_epoch": best_epoch,
                    "bad": bad, "step": step, "epochs": cfg.train.epochs, "batch": B, "rng": json.dumps(rng.bit_generator.state),
                    "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(state_file)

    small_bn = cfg.model.template == "mlp" and cfg.model.norm == "batch"
    try:
        for epoch in range(first, cfg.train.epochs + 1):
            model.train()
            t_epoch = time.time()
            perm = rng.permutation(n_train)
            run_loss, run_n, window_t, window_rows = 0.0, 0, time.time(), 0
            for bi in range(steps_per_epoch):
                if stop_file.exists():
                    raise Stopped()
                if deadline and time.time() > deadline:
                    raise OutOfTime()
                idx = perm[bi * B:(bi + 1) * B]
                if small_bn and len(idx) < 2:
                    continue
                xb = adapter.collate(X["train"], idx, train=True)
                yb = torch.from_numpy(Y["train"][idx]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = adapter.forward(model, xb)
                loss = loss_fn(out.float(), yb) if task != "regression" else loss_fn(out.float().squeeze(1), yb)
                if not torch.isfinite(loss):
                    raise ArithmeticError("The training loss became infinite or NaN. Lower the learning rate.")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                step += 1
                lv = float(loss.item())
                run_loss += lv * len(idx)
                run_n += len(idx)
                window_rows += len(idx)
                if step % 25 == 0 or bi == steps_per_epoch - 1:
                    now = time.time()
                    ev.emit("step", step=step, epoch=round(epoch - 1 + (bi + 1) / steps_per_epoch, 4), loss=lv,
                            lr=float(sched.get_last_lr()[0]), rows_per_s=round(window_rows / max(now - window_t, 1e-6)))
                    window_t, window_rows = now, 0
            dm = dev_metrics()
            score = dm["dev_f1"] if task != "regression" else -dm["dev_rmse"]
            improved = score > best_score + 1e-6
            if improved:
                best_score, best_epoch, bad = score, epoch, 0
                save_model(model, str(ckpt / "best.safetensors"))
            else:
                bad += 1
            rec = {"epoch": epoch, "train_loss": run_loss / max(run_n, 1), **dm, "lr": float(sched.get_last_lr()[0]),
                   "seconds": round(time.time() - t_epoch, 2), "best": improved, "elapsed_seconds": round(time.time() - started, 1)}
            history.append(rec)
            ev.emit("epoch", **rec)
            save_state()
            update_run(run_dir, progress={"epoch": epoch, "epochs": cfg.train.epochs, "best_epoch": best_epoch})
            if cfg.train.patience and bad >= cfg.train.patience:
                ev.emit("note", text=f"Stopped early at epoch {epoch}: dev score has not improved for {bad} epochs. Best was epoch {best_epoch}.")
                break
    except Stopped:
        stopped = keep_state = True
        ev.emit("note", text="Stopped on request. Evaluating the best checkpoint so far.")
    except OutOfTime:
        keep_state = True
        ev.emit("note", text=f"Reached the {cfg.train.max_minutes:g}-minute limit. Evaluating the best checkpoint so far.")
    save_model(model, str(ckpt / "last.safetensors"))
    if not keep_state:  # nothing left to resume
        state_file.unlink(missing_ok=True)
    return model, history, best_epoch, trainable, stopped


def _short(rep: dict) -> dict:
    if rep["task"] == "classification":
        return {"n": rep["n"], "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "correct": rep["correct"],
                "ece": (rep.get("calibration") or {}).get("ece")}
    if rep["task"] == "multilabel":
        return {k: rep[k] for k in ("n", "accuracy", "macro_f1", "micro_f1", "correct")}
    return {"n": rep["n"], "mae": rep["mae"], "rmse": rep["rmse"], "r2": rep["r2"]}


def _versions() -> dict:
    import importlib.metadata as md

    out = {}
    for p in ("torch", "transformers", "scikit-learn", "numpy", "msmf"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run(Path(args.run))


if __name__ == "__main__":
    main()
