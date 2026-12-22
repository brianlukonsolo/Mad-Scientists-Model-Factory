"""Train one pipeline several times, over seeds or cross-validation folds, and report the mean and spread."""

from __future__ import annotations

import copy
import statistics
import time

from ..models.spec import PipelineConfig
from .queue import FINAL


def plan(base: dict, seeds: int, folds: int) -> list[dict]:
    first = int(base["train"]["seed"])
    out = []
    for s in range(max(1, seeds)):
        for k in range(folds if folds >= 2 else 1):
            cfg = copy.deepcopy(base)
            cfg["train"]["seed"] = first + s
            tag = {"seed": first + s}
            if folds >= 2:
                cfg["split"].update(folds=folds, fold=k)
                tag["fold"] = k + 1
            label = " ".join(f"{a} {b}" for a, b in tag.items() if a != "seed" or seeds > 1)
            cfg["name"] = f"{base['name']} · {label}"
            out.append({"config": PipelineConfig(**cfg).model_dump(), "tag": tag})
    return out


def _spread(values: list[float]) -> dict:
    return {"mean": round(statistics.fmean(values), 5), "std": round(statistics.stdev(values), 5) if len(values) > 1 else 0.0,
            "min": round(min(values), 5), "max": round(max(values), 5), "n": len(values)}


def run_repeat(ctx, factory, base: dict, pipeline_id: str | None, seeds: int, folds: int) -> dict:
    todo, rows, group = plan(base, seeds, folds), [], ctx.id
    for i, item in enumerate(todo):
        ctx.progress(i, len(todo), f"Run {i + 1} of {len(todo)}")
        run_id = factory.runs.create(item["config"], pipeline_id, tags={"repeat": group, **item["tag"]})["id"]
        while True:
            try:
                ctx.check()
            except Exception:
                factory.runs.stop(run_id)
                raise
            r = factory.runs.get(run_id) or {}
            if not r or r.get("status") in FINAL:
                break
            time.sleep(0.5)
        sets = (r.get("summary") or {}).get("sets") or {}
        rows.append({"run_id": run_id, "status": r.get("status", "deleted"), **item["tag"], "dev": sets.get("dev"), "test": sets.get("test"),
                     "error": r.get("error")})
    scores: dict[str, dict] = {}
    for part in ("dev", "test"):
        good = [r[part] for r in rows if r[part]]
        keys = [k for k, v in (good[0].items() if good else []) if k not in ("n", "correct") and isinstance(v, (int, float))]
        scores[part] = {k: _spread([g[k] for g in good if isinstance(g.get(k), (int, float))]) for k in keys}
    ctx.progress(len(todo), len(todo), "Done")
    return {"runs": rows, "scores": scores, "seeds": max(1, seeds), "folds": folds,
            "next": "Report the mean with its spread (std). A gain smaller than the spread between seeds is noise."}
