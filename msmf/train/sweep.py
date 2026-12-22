"""Hyperparameter sweeps with Optuna: TPE sampling, median pruning on the dev score, one run at a time.

Each trial is an ordinary queued run (tagged with the sweep id), so it shows up in the run list and the UI.
Trials are scored on the dev set only; the test set stays untouched until you pick a winner.
"""

from __future__ import annotations

import contextlib
import copy
import json
import time
from pathlib import Path
from typing import Any

from ..models.spec import PipelineConfig
from .queue import FINAL

DEFAULT_SPACES: dict[str, dict[str, dict]] = {
    "linear": {"train.lr": {"type": "float", "low": 1e-4, "high": 3e-2, "log": True},
               "train.weight_decay": {"type": "float", "low": 1e-5, "high": 0.1, "log": True}},
    "mlp": {"train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
            "model.hidden.0.units": {"type": "categorical", "choices": [128, 256, 512, 1024]},
            "model.hidden.0.dropout": {"type": "float", "low": 0.0, "high": 0.5},
            "train.label_smoothing": {"type": "float", "low": 0.0, "high": 0.15}},
    "textcnn": {"train.lr": {"type": "float", "low": 3e-4, "high": 3e-3, "log": True},
                "model.filters": {"type": "categorical", "choices": [64, 128, 256]},
                "model.head_dropout": {"type": "float", "low": 0.0, "high": 0.4}},
    "transformer": {"train.lr": {"type": "float", "low": 1e-5, "high": 1e-4, "log": True},
                    "train.batch_size": {"type": "categorical", "choices": [16, 32]},
                    "train.warmup": {"type": "float", "low": 0.0, "high": 0.15},
                    "train.weight_decay": {"type": "float", "low": 0.0, "high": 0.1}},
    "image": {"train.lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
              "model.head_dropout": {"type": "float", "low": 0.0, "high": 0.5}},
    "plugin": {"train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
               "train.weight_decay": {"type": "float", "low": 1e-5, "high": 0.1, "log": True}},
}


def set_path(cfg: dict, path: str, value: Any) -> None:
    """Set cfg['a']['b'][0]['c'] from 'a.b.0.c'."""
    parts = path.split(".")
    cur: Any = cfg
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur.setdefault(p, {})
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def get_path(cfg: dict, path: str) -> Any:
    cur: Any = cfg
    for p in path.split("."):
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    return cur


def validate_space(base: dict, space: dict) -> None:
    for path, s in space.items():
        try:
            get_path(base, path)
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError(f"Search space key {path!r} does not exist in the pipeline config. "
                             "Use dotted paths such as train.lr or model.hidden.0.units.") from None
        if s.get("type") not in ("float", "int", "categorical"):
            raise ValueError(f"{path}: type must be float, int or categorical.")
        if s["type"] == "categorical" and not s.get("choices"):
            raise ValueError(f"{path}: categorical needs a non-empty choices list.")
        if s["type"] in ("float", "int") and not ("low" in s and "high" in s and s["low"] < s["high"]):
            raise ValueError(f"{path}: needs low < high.")


def run_sweep(ctx, factory, base_config: dict, pipeline_id: str | None, space: dict, trials: int, sweep_dir: Path,
              max_minutes_per_trial: float | None) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    task_is_cls = True
    sampler = optuna.samplers.TPESampler(seed=int(base_config.get("train", {}).get("seed", 0)), n_startup_trials=min(5, max(2, trials // 3)))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner, study_name=sweep_dir.name,
                                storage=f"sqlite:///{(sweep_dir / 'study.db').as_posix()}", load_if_exists=True)
    results = []
    best = None
    for i in range(trials):
        ctx.progress(i, trials, f"Trial {i + 1} of {trials}")
        trial = study.ask()
        cfg = copy.deepcopy(base_config)
        params = {}
        for path, s in space.items():
            if s["type"] == "float":
                v = trial.suggest_float(path, s["low"], s["high"], log=bool(s.get("log")))
            elif s["type"] == "int":
                v = trial.suggest_int(path, int(s["low"]), int(s["high"]), log=bool(s.get("log")))
            else:
                v = trial.suggest_categorical(path, s["choices"])
            set_path(cfg, path, v)
            params[path] = v
        if max_minutes_per_trial:
            cfg.setdefault("train", {})["max_minutes"] = max_minutes_per_trial
        cfg["name"] = f"{base_config.get('name', 'Sweep')} · trial {i + 1}"
        cfg = PipelineConfig(**cfg).model_dump()
        run = factory.runs.create(cfg, pipeline_id, tags={"sweep": sweep_dir.name, "trial": i + 1, "params": params})
        run_id = run["id"]
        seen, pruned, score = 0, False, None
        path = factory.ws.run_dir(run_id) / "metrics.jsonl"
        while True:
            try:
                ctx.check()
            except Exception:
                factory.runs.stop(run_id)
                raise
            r = factory.runs.get(run_id) or {}
            if path.exists():
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines[seen:]:
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    seen += 1
                    if ev.get("type") == "epoch":
                        val = ev.get("dev_f1") if "dev_f1" in ev else -ev.get("dev_rmse", 0)
                        task_is_cls = "dev_f1" in ev
                        trial.report(val, ev["epoch"])
                        if not pruned and trial.should_prune():
                            pruned = True
                            factory.runs.stop(run_id)
            if not r or r["status"] in FINAL:
                break
            time.sleep(1.0)
        r = factory.runs.get(run_id) or {}
        dev = ((r.get("summary") or {}).get("sets") or {}).get("dev") or {}
        if r.get("status") == "failed":
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            state = "failed"
        elif pruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            state = "pruned"
        else:
            score = dev.get("macro_f1") if task_is_cls else (-dev["rmse"] if "rmse" in dev else None)
            if score is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                state = "failed"
            else:
                study.tell(trial, score)
                state = "complete"
        rec = {"trial": i + 1, "run_id": run_id, "state": state, "params": params, "dev_score": score, "error": r.get("error")}
        results.append(rec)
        if score is not None and (best is None or score > best["dev_score"]):
            best = rec
        ctx.note(f"Trial {i + 1}: {state}" + (f", dev {'macro F1' if task_is_cls else '-RMSE'} {score:.4f}" if score is not None else ""))
        (sweep_dir / "trials.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    ctx.progress(trials, trials, "Done")
    importance = {}
    with contextlib.suppress(Exception):  # importance needs enough varied trials
        if sum(r["state"] == "complete" for r in results) >= 4:
            importance = {k: round(v, 3) for k, v in optuna.importance.get_param_importances(study).items()}
    return {"sweep": sweep_dir.name, "metric": "dev macro F1" if task_is_cls else "dev -RMSE", "trials": results, "best": best,
            "importance": importance,
            "next": "msmf_apply_run copies the best run's settings into the pipeline. Then msmf_repeat_training shows whether the gain holds over "
                    "several seeds, and msmf_get_evaluation gives its test score."}


def default_space(template: str) -> dict:
    return copy.deepcopy(DEFAULT_SPACES.get(template, DEFAULT_SPACES["mlp"]))



