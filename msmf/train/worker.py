"""Training worker. Runs in its own process: python -m msmf.train.worker --run <run folder>

It reads run.json, trains, evaluates every split and writes events to metrics.jsonl as it goes.
A file named STOP in the run folder asks it to stop after the current step.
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
from ..eval.metrics import classification_report, latency, regression_report
from ..models.builder import build, layer_table
from ..models.features import Featurizer
from ..models.spec import PipelineConfig
from ..store import Workspace, now_iso, read_json, write_json
from ..system import gpu_info


class Stopped(Exception):
    pass


class Events:
    def __init__(self, path: Path):
        self._f = open(path, "a", encoding="utf-8")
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
    stop_file = run_dir / "STOP"
    monitor_stop = threading.Event()
    status, error = "done", None
    try:
        status = _train_and_evaluate(run_dir, cfg, ev, stop_file, monitor_stop, started)
    except DataError as e:
        status, error = "failed", str(e)
    except Exception as e:  # noqa: BLE001 - every failure must reach the UI
        import torch

        if isinstance(e, torch.cuda.OutOfMemoryError):
            b = cfg.train.batch_size
            error = f"The GPU ran out of memory at batch size {b}. Try batch size {max(1, b // 2)}, or fewer or narrower layers."
        else:
            error = f"{type(e).__name__}: {e}"
        status = "failed"
        (run_dir / "logs").mkdir(exist_ok=True)
        with open(run_dir / "logs" / "error.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
    finally:
        monitor_stop.set()
    seconds = round(time.time() - started, 1)
    update_run(run_dir, status=status, finished=now_iso(), seconds=seconds, error=error)
    ev.emit("status", status=status, error=error, seconds=seconds)


def _train_and_evaluate(run_dir: Path, cfg: PipelineConfig, ev: Events, stop_file: Path, monitor_stop: threading.Event, started: float) -> str:
    run_info = read_json(run_dir / "run.json")
    settings = load_settings(Path(run_info["workspace"]))
    ds = DatasetStore(Workspace(settings.workspace), settings)
    if not cfg.dataset_id:
        raise DataError("Choose a dataset in the Data block first.")
    manifest = ds.get(cfg.dataset_id)
    f = cfg.fields
    if not f.target or not f.inputs:
        raise DataError("Choose the input columns and the column to predict in the Field map block.")

    ev.emit("phase", text="Loading data")
    base = ds.load(cfg.dataset_id, manifest["profile_split"])
    task = f.task if f.task != "auto" else infer_task(base[f.target])
    frames, notes = ds.materialize(cfg.dataset_id, f.model_dump(), cfg.split.model_dump(), task)
    for n in notes:
        ev.emit("note", text=n)

    ev.emit("phase", text="Building features")
    feat = Featurizer.plan(cfg.features, manifest["columns"], f.inputs).fit(frames["train"])
    X = {k: feat.transform(df) for k, df in frames.items()}
    in_dim = feat.dim
    write_json(run_dir / "featurizer.json", feat.to_dict())

    target = f.target
    if task == "classification":
        labels = sorted(frames["train"][target].astype(str).unique().tolist())
        index = {l: i for i, l in enumerate(labels)}
        Y = {}
        for k, df in frames.items():
            yk = df[target].astype(str).map(index)
            keep = yk.notna().to_numpy()
            if not keep.all():
                ev.emit("note", text=f"Ignored {int((~keep).sum()):,} {k} rows whose label never appears in training.")
                frames[k] = df[keep].reset_index(drop=True)
                X[k] = X[k][keep]
                yk = yk[keep]
            Y[k] = np.array(yk.astype(int).to_numpy(), dtype=np.int64)
        out_dim = len(labels)
        y_scale = None
        if out_dim < 2:
            raise DataError(f"The training data has only one value in {target}, so there is nothing to learn.")
    else:
        labels = []
        ytr = pd.to_numeric(frames["train"][target], errors="coerce")
        mean, std = float(ytr.mean()), float(ytr.std() or 1.0)
        y_scale = (mean, std)
        Y = {}
        for k, df in frames.items():
            yk = pd.to_numeric(df[target], errors="coerce")
            keep = yk.notna().to_numpy()
            frames[k], X[k] = df[keep].reset_index(drop=True), X[k][keep]
            Y[k] = np.array((yk[keep].to_numpy(np.float64) - mean) / std, dtype=np.float32)
        out_dim = 1
    write_json(run_dir / "labels.json", {"task": task, "labels": labels, "y_scale": y_scale, "target": target})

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

    model = build(cfg.model, in_dim, out_dim).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    processor = torch.cuda.get_device_name(0) if use_cuda else (platform.processor() or "CPU")
    amp = use_cuda and cfg.train.precision == "auto" and torch.cuda.is_bf16_supported()
    ev.emit("model", layers=layer_table(cfg.model, in_dim, out_dim), trainable=trainable, in_dim=in_dim, out_dim=out_dim,
            device=device.type, processor=processor, precision="bf16" if amp else "fp32", task=task, labels=labels,
            rows={k: int(v.shape[0]) for k, v in X.items()}, features=feat.describe())

    n_train = X["train"].shape[0]
    B = cfg.train.batch_size
    steps_per_epoch = max(1, math.ceil(n_train / B))
    total_steps = steps_per_epoch * cfg.train.epochs
    warm = max(1, int(cfg.train.warmup * total_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    if task == "classification":
        weight = None
        if cfg.train.class_weights == "balanced":
            counts = np.bincount(Y["train"], minlength=out_dim).astype(np.float64)
            w = n_train / (out_dim * np.maximum(counts, 1))
            w = np.clip(w / w.mean(), 0.1, 10)
            weight = torch.tensor(w, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.train.label_smoothing)
        eval_loss_fn = nn.CrossEntropyLoss()
    else:
        loss_fn = eval_loss_fn = nn.MSELoss()

    def batch_x(Xs, idx):
        return torch.from_numpy(Xs[idx].toarray()).to(device, non_blocking=True)

    def predict(Xs, bs: int = 2048, net=None, dev=None) -> np.ndarray:
        net = net or model
        dev = dev or device
        net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, Xs.shape[0], bs):
                xb = torch.from_numpy(Xs[i:i + bs].toarray()).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                    o = net(xb)
                o = o.float()
                outs.append((torch.softmax(o, 1) if task == "classification" else o.squeeze(1)).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, out_dim))

    def dev_metrics() -> dict:
        p = predict(X["dev"])
        y = Y["dev"]
        if task == "classification":
            from sklearn.metrics import f1_score

            loss = float(eval_loss_fn(torch.log(torch.from_numpy(np.clip(p, 1e-7, 1))), torch.from_numpy(y)).item()) if len(y) else 0.0
            # NLL on probabilities equals cross-entropy on logits
            pred = p.argmax(1)
            return {"dev_loss": loss, "dev_acc": float((pred == y).mean()),
                    "dev_f1": float(f1_score(y, pred, average="macro", labels=range(out_dim), zero_division=0)), "score": None}
        rmse = float(np.sqrt(np.mean((p - y) ** 2))) * (y_scale[1] if y_scale else 1)
        return {"dev_loss": float(np.mean((p - y) ** 2)), "dev_rmse": rmse, "score": None}

    ckpt = run_dir / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    from safetensors.torch import load_file, save_file

    def save(name: str):
        save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}, str(ckpt / f"{name}.safetensors"))

    ev.emit("phase", text="Training")
    ev.emit("plan", epochs=cfg.train.epochs, steps_per_epoch=steps_per_epoch, batch=B, train_rows=n_train)
    rng = np.random.default_rng(cfg.train.seed)
    history, best_score, best_epoch, bad = [], -float("inf"), 0, 0
    step, stopped = 0, False
    small_bn = cfg.model.norm == "batch"
    try:
        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            t_epoch = time.time()
            perm = rng.permutation(n_train)
            run_loss, run_n, window_t, window_rows = 0.0, 0, time.time(), 0
            for bi in range(steps_per_epoch):
                if stop_file.exists():
                    raise Stopped()
                idx = perm[bi * B:(bi + 1) * B]
                if small_bn and len(idx) < 2:
                    continue
                xb = batch_x(X["train"], idx)
                yb = torch.from_numpy(Y["train"][idx]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = model(xb)
                loss = loss_fn(out.float(), yb) if task == "classification" else loss_fn(out.float().squeeze(1), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
            score = dm["dev_f1"] if task == "classification" else -dm["dev_rmse"]
            improved = score > best_score + 1e-6
            if improved:
                best_score, best_epoch, bad = score, epoch, 0
                save("best")
            else:
                bad += 1
            save("last")
            rec = {"epoch": epoch, "train_loss": run_loss / max(run_n, 1), **{k: v for k, v in dm.items() if k != "score"},
                   "lr": float(sched.get_last_lr()[0]), "seconds": round(time.time() - t_epoch, 2), "best": improved,
                   "elapsed_seconds": round(time.time() - started, 1)}
            history.append(rec)
            ev.emit("epoch", **rec)
            update_run(run_dir, progress={"epoch": epoch, "epochs": cfg.train.epochs, "best_epoch": best_epoch})
            if cfg.train.patience and bad >= cfg.train.patience:
                ev.emit("note", text=f"Stopped early at epoch {epoch}: dev score has not improved for {bad} epochs. Best was epoch {best_epoch}.")
                break
    except Stopped:
        stopped = True
        ev.emit("note", text="Stopped on request. Evaluating the best checkpoint so far.")
        if not (ckpt / "best.safetensors").exists():
            return "stopped"

    ev.emit("phase", text="Evaluating")
    model.load_state_dict(load_file(str(ckpt / "best.safetensors"), device=str(device)))
    evdir = run_dir / "eval"
    evdir.mkdir(exist_ok=True)
    reports = {}
    for name in X:
        if name == "train" or X[name].shape[0] == 0:
            continue
        p = predict(X[name])
        df = frames[name]
        texts = df[feat.text_cols[0]].astype(str).tolist() if feat.text_cols else None
        slices = df[f.slice].astype(str).to_numpy() if f.slice and f.slice in df.columns else None
        if task == "classification":
            rep = classification_report(Y[name], p, labels, slices, texts, cfg.evaluate.threshold, seed=cfg.train.seed)
            pred_df = pd.DataFrame({"true": [labels[i] for i in Y[name]], "pred": [labels[i] for i in p.argmax(1)], "confidence": p.max(1)})
        else:
            m, s = y_scale
            yt, yp = Y[name] * s + m, p * s + m
            rep = regression_report(yt, yp, slices, texts, seed=cfg.train.seed)
            pred_df = pd.DataFrame({"true": yt, "pred": yp})
        if slices is not None:
            pred_df["slice"] = slices
        pred_df.to_parquet(evdir / f"{name}.predictions.parquet", index=False)
        rep["set"] = name
        write_json(evdir / f"{name}.json", rep)
        reports[name] = rep
        ev.emit("eval", set=name, summary=_short(rep))

    # Latency for one row at a time, including feature extraction.
    lat = {}
    sample = frames.get("test", frames["dev"]).head(200)
    if len(sample):
        cpu_model = copy.deepcopy(model).cpu().float().eval()
        for dev_name, net, dev in (("cpu", cpu_model, torch.device("cpu")), ("cuda", model, device)):
            if dev_name == "cuda" and device.type != "cuda":
                continue
            times = []
            with torch.no_grad():
                for i in range(len(sample)):
                    t0 = time.perf_counter()
                    xr = torch.from_numpy(feat.transform(sample.iloc[[i]]).toarray()).to(dev)
                    net(xr)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
            lat[dev_name] = latency(times[5:] if len(times) > 10 else times)
    write_json(run_dir / "eval" / "latency.json", lat)

    summary = {"task": task, "best_epoch": best_epoch, "epochs_run": len(history), "trainable": trainable, "in_dim": in_dim,
               "out_dim": out_dim, "device": device.type, "processor": processor, "stopped": stopped,
               "sets": {k: _short(v) for k, v in reports.items()}, "latency": lat}
    update_run(run_dir, summary=summary)
    write_json(run_dir / "training.json", {
        "model": cfg.name, "template": cfg.model.template, "hidden": [l.units for l in cfg.model.layers()], "device": device.type,
        "processor": processor, "seed": cfg.train.seed, "lr": cfg.train.lr, "batch": B, "epochs": len(history),
        "rows": n_train, "dev_rows": int(X["dev"].shape[0]), "labels": labels, "params": trainable, "history": history})
    return "stopped" if stopped else "done"


def _short(rep: dict) -> dict:
    if rep["task"] == "classification":
        return {"n": rep["n"], "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "correct": rep["correct"]}
    return {"n": rep["n"], "mae": rep["mae"], "rmse": rep["rmse"], "r2": rep["r2"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run(Path(args.run))


if __name__ == "__main__":
    main()
