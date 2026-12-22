"""Background tasks that need PyTorch, run as: python -m msmf.tasks <job folder>

The job folder holds job.json (kind and params). The task writes progress into job.json and its answer
into result.json. Kinds: export, evaluate, predict.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from .jobs import task_progress, task_result
from .store import read_json, write_json


def evaluate(run_dir: Path, dataset_id: str, split: str | None, progress) -> dict:
    """Score a finished run on another dataset (or another split), with the same metrics as training."""
    import numpy as np

    from .config import load_settings
    from .data.datasets import DatasetStore
    from .data.io import parse_labels
    from .eval.metrics import classification_report, multilabel_report, regression_report
    from .models.adapters import LoadedModel
    from .store import Workspace

    run = read_json(run_dir / "run.json")
    settings = load_settings(Path(run["workspace"]))
    ds = DatasetStore(Workspace(settings.workspace), settings)
    m = ds.get(dataset_id)
    progress(0, 3, "Loading the model")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = LoadedModel(run_dir, device=device)
    split = split or ("test" if "test" in m["splits"] else m["profile_split"])
    df = ds.load(dataset_id, split)
    cfg = run["config"]
    target = cfg["fields"]["target"]
    missing = [c for c in loaded.meta["inputs"] + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset {dataset_id} has no column {', '.join(missing)}. The model reads {', '.join(loaded.meta['inputs'])} "
                         f"and predicts {target}.")
    progress(1, 3, f"Predicting {len(df):,} rows")
    probs = loaded.raw(df[loaded.meta["inputs"]])
    text_cols = loaded.meta["inputs"]
    texts = df[text_cols].astype(str).agg(" | ".join, axis=1).tolist()
    slice_col = cfg["fields"].get("slice")
    slices = df[slice_col].astype(str).to_numpy() if slice_col and slice_col in df.columns else None
    progress(2, 3, "Scoring")
    import pandas as pd

    src = np.arange(len(df))
    if loaded.task == "classification":
        index = {l: i for i, l in enumerate(loaded.labels)}
        y = df[target].astype(str).map(index)
        keep = y.notna().to_numpy()
        unknown = int((~keep).sum())
        rep = classification_report(y[keep].astype(int).to_numpy(), probs[keep], loaded.labels,
                                    slices[keep] if slices is not None else None, [t for t, k in zip(texts, keep) if k],
                                    cfg["evaluate"]["threshold"])
        rep["unknown_label_rows"] = unknown
        if unknown:
            unseen = sorted(set(df[target].astype(str)[~keep].unique().tolist()))[:20]
            rep["unknown_labels"] = unseen
        lab, order = loaded.labels, np.argsort(-probs, axis=1)
        pred_df = pd.DataFrame({"input": texts, "true": df[target].astype(str), "pred": [lab[i] for i in order[:, 0]], "confidence": probs.max(1),
                                "second": [lab[i] for i in order[:, 1]] if len(lab) > 1 else None})[keep]
    elif loaded.task == "multilabel":
        from .train.worker import multilabel_frame

        sets = df[target].map(parse_labels)
        keep = np.ones(len(df), bool)
        y = np.array([[l in row for l in loaded.labels] for row in sets], bool).reshape(len(df), len(loaded.labels))
        unseen = sorted({l for row in sets for l in row} - set(loaded.labels))
        rep = multilabel_report(y, probs, loaded.labels, slices, texts, loaded.label_threshold)
        rep["unknown_label_rows"] = sum(any(l in unseen for l in row) for row in sets)
        if unseen:
            rep["unknown_labels"] = unseen[:20]
        pred_df = multilabel_frame(probs, y, loaded.labels, loaded.label_threshold, texts).drop(columns="row")
    else:
        y = pd.to_numeric(df[target], errors="coerce").to_numpy(np.float64)
        keep = ~np.isnan(y)
        rep = regression_report(y[keep], probs[keep], slices[keep] if slices is not None else None, [t for t, k in zip(texts, keep) if k])
        pred_df = pd.DataFrame({"input": texts, "true": y, "pred": probs})[keep]
    if slices is not None:
        pred_df["slice"] = slices[keep]
    pred_df = pred_df.assign(src_split=split, src_row=src[keep])
    pred_df.insert(0, "row", np.arange(len(pred_df)))
    rep.update(set=f"{dataset_id}:{split}", dataset_id=dataset_id, dataset_name=m["name"], split=split)
    safe = f"extra-{dataset_id}-{split}".replace("/", "-")
    pred_df.to_parquet(run_dir / "eval" / f"{safe}.predictions.parquet", index=False)
    write_json(run_dir / "eval" / f"{safe}.json", rep)
    from .docs.cards import write_model_card

    write_model_card(run_dir)
    short = ({"n": rep["n"], "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"]} if loaded.task != "regression"
             else {"n": rep["n"], "mae": rep["mae"], "rmse": rep["rmse"], "r2": rep["r2"]})
    progress(3, 3, "Done")
    return {"set": safe, "summary": short, "unknown_label_rows": rep.get("unknown_label_rows", 0)}


def predict_table(run_dir: Path, name: str, threshold: float | None, progress, dataset_id: str | None = None, split: str | None = None,
                  path: str | None = None, fmt: str = "csv") -> dict:
    """Run a model over a whole dataset split or a data file, a chunk at a time, and save the answers as a file."""
    import pandas as pd

    from .config import load_settings
    from .data.datasets import DatasetStore, resolve_allowed
    from .data.io import read_table
    from .models.adapters import LoadedModel
    from .store import Workspace, now_iso

    run = read_json(run_dir / "run.json")
    settings = load_settings(Path(run["workspace"]))
    progress(0, None, "Loading the rows and the model")
    if dataset_id:
        ds = DatasetStore(Workspace(settings.workspace), settings)
        split = split or ds.get(dataset_id)["profile_split"]
        df, source = ds.load(dataset_id, split), f"{dataset_id}:{split}"
    else:
        df, source = read_table(resolve_allowed(path, settings)), path
    import torch

    loaded = LoadedModel(run_dir, device="cuda" if torch.cuda.is_available() else "cpu")
    missing = [c for c in loaded.meta["inputs"] if c not in df.columns]
    if missing:
        raise ValueError(f"The data has no column {', '.join(missing)}. The model reads {', '.join(loaded.meta['inputs'])}.")
    answers: list[dict] = []
    for i in range(0, len(df), 2000):
        answers += loaded.answers(loaded.raw(df[loaded.meta["inputs"]].iloc[i:i + 2000]), 1, threshold)
        progress(min(i + 2000, len(df)), len(df), f"{min(i + 2000, len(df)):,} of {len(df):,} rows")
    out = df.reset_index(drop=True)
    if loaded.task == "regression":
        out["predicted"] = [a["value"] for a in answers]
        stats = {"mean": float(out["predicted"].mean()), "min": float(out["predicted"].min()), "max": float(out["predicted"].max())} if len(out) else {}
    else:
        import json

        multi = loaded.task == "multilabel"
        out["predicted"] = [json.dumps(a["labels"], ensure_ascii=False) if multi else a["label"] for a in answers]
        out["confidence"] = [a["confidence"] for a in answers]
        counts = pd.Series([l for a in answers for l in (a["labels"] if multi else [a["label"]])], dtype=object).value_counts()
        stats = {"labels": {k: int(v) for k, v in counts.items()}}
        if not multi:
            out["clarify"] = [a["clarify"] for a in answers]
            stats["clarify"] = int(out["clarify"].sum())
    folder = run_dir / "predictions"
    folder.mkdir(exist_ok=True)
    out.to_parquet(folder / f"{name}.parquet", index=False)
    if fmt == "csv":
        out.to_csv(folder / f"{name}.csv", index=False)
    elif fmt == "jsonl":
        out.to_json(folder / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    rec = {"name": name, "source": source, "rows": len(out), "created": now_iso(), "task": loaded.task, "threshold": threshold, **stats,
           "file": f"predictions/{name}.{fmt}"}
    write_json(folder / f"{name}.json", rec)
    return rec


def main() -> None:
    job_dir = Path(sys.argv[1])
    job = read_json(job_dir / "job.json")
    params = job["params"]

    def progress(done, total=None, text=None):
        task_progress(job_dir, done, total, text)

    try:
        if job["kind"] == "export":
            from .serve.export import run_export

            res = run_export(Path(params["run_dir"]), params["formats"], progress)
        elif job["kind"] == "evaluate":
            res = evaluate(Path(params["run_dir"]), params["dataset_id"], params.get("split"), progress)
        elif job["kind"] == "predict":
            res = predict_table(Path(params.pop("run_dir")), progress=progress, **params)
        else:
            raise ValueError(f"Unknown task kind {job['kind']}")
        task_result(job_dir, res)
    except Exception as e:  # noqa: BLE001 - report every failure as JSON
        (job_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        msg = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
        task_result(job_dir, None, msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
