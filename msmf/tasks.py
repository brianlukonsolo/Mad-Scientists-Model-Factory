"""Background tasks that need PyTorch, run as: python -m msmf.tasks <job folder>

The job folder holds job.json (kind and params). The task writes progress into job.json and its answer
into result.json. Kinds: export, evaluate, dryrun.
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
    from .eval.metrics import classification_report, regression_report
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
    else:
        import pandas as pd

        y = pd.to_numeric(df[target], errors="coerce").to_numpy(np.float64)
        keep = ~np.isnan(y)
        rep = regression_report(y[keep], probs[keep], slices[keep] if slices is not None else None, [t for t, k in zip(texts, keep) if k])
    rep.update(set=f"{dataset_id}:{split}", dataset_id=dataset_id, dataset_name=m["name"], split=split)
    safe = f"extra-{dataset_id}-{split}".replace("/", "-")
    write_json(run_dir / "eval" / f"{safe}.json", rep)
    from .docs.cards import write_model_card

    write_model_card(run_dir)
    short = ({"n": rep["n"], "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"]} if loaded.task == "classification"
             else {"n": rep["n"], "mae": rep["mae"], "rmse": rep["rmse"], "r2": rep["r2"]})
    progress(3, 3, "Done")
    return {"set": safe, "summary": short, "unknown_label_rows": rep.get("unknown_label_rows", 0)}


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
