"""Datasets: register from an upload or a linked path, cache, profile, split and check."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..config import Settings
from ..store import Workspace, now_iso, read_json, sha256_file, slugify, write_json
from .io import is_supported, read_table, split_for

STANDARD_SPLITS = ("train", "dev", "test")
TARGET_NAMES = ("label", "labels", "target", "class", "y", "mode", "intent", "category", "outcome")
SLICE_NAMES = ("domain", "slice", "group", "source", "segment", "region")
GROUP_NAMES = ("conversation_id", "conversation", "session_id", "group_id", "thread_id", "user_id")


class DataError(ValueError):
    """A problem the user can fix (bad path, unsupported file, missing column)."""


def resolve_allowed(path_str: str, settings: Settings) -> Path:
    """Resolve a user path and refuse anything outside the allowed roots."""
    if not path_str.strip():
        raise DataError("Enter a folder or file path.")
    p = Path(os.path.expandvars(path_str.strip().strip('"'))).expanduser()
    try:
        real = p.resolve(strict=True)
    except FileNotFoundError:
        raise DataError(f"Nothing exists at {p}.") from None
    for root in settings.allowed_roots:
        r = Path(root).resolve()
        if os.path.normcase(str(real)).startswith(os.path.normcase(str(r)).rstrip("\\/") + os.sep) or os.path.normcase(str(real)) == os.path.normcase(str(r)):
            return real
    raise DataError(f"{real} is outside the allowed folders. Add its folder in Settings first.")


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:  # mixed object columns: store them as text
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].map(lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        df.to_parquet(path, index=False)


class DatasetStore:
    def __init__(self, ws: Workspace, settings: Settings):
        self.ws = ws
        self.settings = settings

    # ---------- listing ----------
    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.ws.datasets.iterdir()):
            m = read_json(d / "manifest.json")
            if m:
                out.append(self._summary(m))
        out.sort(key=lambda m: m["created"], reverse=True)
        return out

    def _summary(self, m: dict) -> dict:
        return {k: m[k] for k in ("id", "name", "version", "created", "source", "splits", "extra_sets", "rows", "skipped") if k in m}

    def get(self, dataset_id: str) -> dict:
        m = read_json(self.ws.dataset_dir(dataset_id) / "manifest.json")
        if not m:
            raise DataError(f"Dataset {dataset_id} does not exist.")
        return m

    # ---------- registration ----------
    def link(self, path_str: str, name: str | None = None) -> dict:
        target = resolve_allowed(path_str, self.settings)
        files = self._collect(target)
        return self._register(files, name or default_name(target), {"kind": "link", "path": str(target)})

    def upload(self, items: Iterable[tuple[str, Any]], name: str | None = None) -> dict:
        staging = self.ws.uploads / f"up-{os.getpid()}-{np.random.randint(1_000_000_000)}"
        staging.mkdir(parents=True)
        paths = []
        for filename, stream in items:
            safe = Path(filename).name
            if not is_supported(Path(safe)):
                shutil.rmtree(staging, ignore_errors=True)
                raise DataError(f"{safe} is not a supported file. Use CSV, TSV, JSONL, JSON or Parquet.")
            dest = staging / safe
            with open(dest, "wb") as f:
                shutil.copyfileobj(stream, f, 1 << 20)
            paths.append(dest)
        if not paths:
            raise DataError("Choose at least one file to upload.")
        label = name or (paths[0].stem if len(paths) == 1 else "upload")
        return self._register(paths, label, {"kind": "upload", "path": None}, staging=staging)

    def _collect(self, target: Path) -> list[Path]:
        if target.is_file():
            if not is_supported(target):
                raise DataError(f"{target.name} is not a supported file. Use CSV, TSV, JSONL, JSON or Parquet.")
            return [target]
        files = sorted(p for p in target.iterdir() if p.is_file() and is_supported(p))
        if not files:
            raise DataError(f"No CSV, TSV, JSONL, JSON or Parquet files in {target}.")
        return files

    def _register(self, files: list[Path], name: str, source: dict, staging: Path | None = None) -> dict:
        hashes = [sha256_file(p) for p in files]
        slug = slugify(name, "dataset")
        # Same files already registered: reuse that version.
        versions = []
        for d in self.ws.datasets.glob(f"{slug}-v*"):
            m = read_json(d / "manifest.json")
            if m:
                versions.append(m["version"])
                if m.get("fingerprint", sorted(f["sha256"] for f in m["files"])) == sorted(hashes):
                    if staging:
                        shutil.rmtree(staging, ignore_errors=True)
                    return m
        version = max(versions, default=0) + 1
        dataset_id = f"{slug}-v{version}"
        ddir = self.ws.dataset_dir(dataset_id)
        ddir.mkdir(parents=True, exist_ok=False)
        if staging:  # uploads are kept inside the dataset folder
            raw = ddir / "raw"
            staging.rename(raw)
            files = [raw / p.name for p in files]

        frames: dict[str, list[pd.DataFrame]] = {}
        file_info, skipped = [], []
        for p, h in zip(files, hashes):
            try:
                df = read_table(p)
            except Exception as e:  # report which file failed and why
                if len(files) > 1:
                    skipped.append({"name": p.name, "reason": f"could not be read ({e})"})
                    continue
                shutil.rmtree(ddir, ignore_errors=True)
                raise DataError(f"Could not read {p.name}: {e}") from None
            if len(files) > 1 and len(df) < 2:
                skipped.append({"name": p.name, "reason": "holds a single record, not a table of rows"})
                continue
            split = split_for(p)
            frames.setdefault(split, []).append(df)
            file_info.append({"name": p.name, "path": str(p), "split": split, "rows": int(len(df)),
                              "bytes": p.stat().st_size, "sha256": h})
        if not frames:
            shutil.rmtree(ddir, ignore_errors=True)
            raise DataError("None of the files hold rows of data.")

        # Extra files only count as evaluation sets when they look like the training data.
        base_key = "train" if "train" in frames else None
        if base_key:
            base_cols = set(frames[base_key][0].columns)
            for split in [s for s in frames if s not in STANDARD_SPLITS]:
                cols = set(frames[split][0].columns)
                if len(cols & base_cols) < 0.5 * len(base_cols):
                    for fi in [f for f in file_info if f["split"] == split]:
                        skipped.append({"name": fi["name"], "reason": "has different columns from the training file"})
                        file_info.remove(fi)
                    del frames[split]

        splits, extra = {}, {}
        for split, dfs in frames.items():
            df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
            _write_parquet(df, ddir / "cache" / f"{split}.parquet")
            (splits if split in STANDARD_SPLITS else extra)[split] = int(len(df))
        if not splits:  # no train/dev/test names: everything is one pool
            first = next(iter(extra))
            if len(extra) == 1:
                (ddir / "cache" / f"{first}.parquet").rename(ddir / "cache" / "pool.parquet")
                splits, extra = {"pool": extra[first]}, {}
            else:
                pool = pd.concat([pd.read_parquet(ddir / "cache" / f"{k}.parquet") for k in extra], ignore_index=True)
                _write_parquet(pool, ddir / "cache" / "pool.parquet")
                for k in extra:
                    (ddir / "cache" / f"{k}.parquet").unlink()
                splits, extra = {"pool": int(len(pool))}, {}

        base = "train" if "train" in splits else next(iter(splits))
        profile = profile_frame(pd.read_parquet(ddir / "cache" / f"{base}.parquet"))
        manifest = {
            "id": dataset_id, "name": name, "version": version, "created": now_iso(),
            "source": source, "fingerprint": sorted(hashes), "files": file_info, "skipped": skipped, "splits": splits, "extra_sets": extra,
            "rows": int(sum(splits.values()) + sum(extra.values())), "profile_split": base,
            "columns": profile["columns"], "suggest": profile["suggest"],
        }
        write_json(ddir / "manifest.json", manifest)
        return manifest

    # ---------- loading ----------
    def load(self, dataset_id: str, split: str) -> pd.DataFrame:
        p = self.ws.dataset_dir(dataset_id) / "cache" / f"{split}.parquet"
        if not p.exists():
            raise DataError(f"Dataset {dataset_id} has no {split} split.")
        return pd.read_parquet(p)

    def preview(self, dataset_id: str, split: str | None = None, n: int = 50) -> dict:
        m = self.get(dataset_id)
        split = split or m["profile_split"]
        df = self.load(dataset_id, split).head(n)
        df = df.astype(object).where(pd.notna(df), None)
        rows = [{c: (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:300]) for c, v in r.items()} for r in df.to_dict("records")]
        return {"split": split, "columns": list(df.columns), "rows": rows}

    def target_profile(self, dataset_id: str, target: str) -> dict:
        m = self.get(dataset_id)
        df = self.load(dataset_id, m["profile_split"])
        if target not in df.columns:
            raise DataError(f"Column {target} is not in this dataset.")
        col = df[target]
        task = infer_task(col)
        if task == "classification":
            counts = col.dropna().astype(str).value_counts()
            return {"task": task, "classes": [{"label": k, "count": int(v)} for k, v in counts.items()], "missing": int(col.isna().sum())}
        x = pd.to_numeric(col, errors="coerce")
        hist, edges = np.histogram(x.dropna(), bins=20)
        return {"task": task, "stats": {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std())},
                "histogram": {"counts": hist.tolist(), "edges": edges.tolist()}, "missing": int(x.isna().sum())}

    # ---------- splits ----------
    def materialize(self, dataset_id: str, fields: dict, split_cfg: dict, task: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
        """Return train/dev/test frames plus extra sets, and notes about what was done."""
        m = self.get(dataset_id)
        notes: list[str] = []
        target, group = fields.get("target"), fields.get("group")
        seed = int(split_cfg.get("seed", 20261220))
        dev_frac = float(split_cfg.get("dev", 0.1))
        test_frac = float(split_cfg.get("test", 0.1))
        mode = split_cfg.get("mode", "files")
        if "pool" in m["splits"] or "train" not in m["splits"]:
            mode = "random"

        if mode == "files":
            out = {s: self.load(dataset_id, s) for s in STANDARD_SPLITS if s in m["splits"]}
            if "dev" not in out:
                out["train"], out["dev"] = _carve(out["train"], dev_frac, target if task == "classification" else None, group, seed)
                notes.append(f"No dev file, so {dev_frac:.0%} of training rows became the dev set.")
            if "test" not in out:
                out["train"], out["test"] = _carve(out["train"], test_frac / (1 - dev_frac), target if task == "classification" else None, group, seed + 1)
                notes.append(f"No test file, so part of the training rows became the test set.")
        else:
            parts = [self.load(dataset_id, s) for s in ("pool", "train", "dev", "test") if s in m["splits"]]
            pool = pd.concat(parts, ignore_index=True)
            strat = target if task == "classification" else None
            rest, test = _carve(pool, test_frac, strat, group, seed)
            train, dev = _carve(rest, dev_frac / (1 - test_frac), strat, group, seed + 1)
            out = {"train": train, "dev": dev, "test": test}
            notes.append(f"Random split with seed {seed}: {len(train):,} train, {len(dev):,} dev, {len(test):,} test.")

        needed = [c for c in (fields.get("inputs") or []) + [target] if c]
        unusable = []
        for name in m.get("extra_sets", {}):
            df = self.load(dataset_id, name)
            if any(c not in df.columns for c in needed):
                unusable.append(name)
                continue
            out[name] = df
        if unusable:
            notes.append(f"Skipped {len(unusable)} evaluation sets that lack the chosen columns: {', '.join(unusable)}.")
        for k in list(out):
            if target and target in out[k].columns:
                before = len(out[k])
                out[k] = out[k][out[k][target].notna()].reset_index(drop=True)
                if len(out[k]) < before:
                    notes.append(f"Dropped {before - len(out[k]):,} {k} rows with no {target} value.")
        return out, notes

    def split_counts(self, dataset_id: str, split_cfg: dict) -> dict:
        m = self.get(dataset_id)
        s = m["splits"]
        mode = split_cfg.get("mode", "files")
        dev_frac, test_frac = float(split_cfg.get("dev", 0.1)), float(split_cfg.get("test", 0.1))
        if "train" in s and mode == "files":
            tr = s["train"]
            dev = s.get("dev", round(tr * dev_frac))
            test = s.get("test", round(tr * test_frac))
            tr = tr - (0 if "dev" in s else dev) - (0 if "test" in s else test)
            return {"mode": "files", "train": tr, "dev": dev, "test": test, "extra": m.get("extra_sets", {})}
        total = sum(s.values())
        test = round(total * test_frac)
        dev = round(total * dev_frac)
        return {"mode": "random", "train": total - dev - test, "dev": dev, "test": test, "extra": m.get("extra_sets", {})}

    # ---------- checks ----------
    def checks(self, dataset_id: str, fields: dict, split_cfg: dict) -> list[dict]:
        target, inputs, group = fields.get("target"), fields.get("inputs") or [], fields.get("group")
        if not target or not inputs:
            return [{"level": "block", "text": "Choose at least one input column and the column to predict."}]
        m = self.get(dataset_id)
        cols = {c["name"] for c in m["columns"]}
        missing = [c for c in inputs + [target] if c not in cols]
        if missing:
            return [{"level": "block", "text": f"Missing column: {', '.join(missing)}."}]
        task = infer_task(self.load(dataset_id, m["profile_split"])[target])
        frames, notes = self.materialize(dataset_id, fields, split_cfg, task)
        out = [{"level": "info", "text": n} for n in notes]
        key = lambda df: df[inputs].astype(str).agg("\u241f".join, axis=1)
        train_keys = set(key(frames["train"]))
        for other in ("dev", "test"):
            dup = key(frames[other]).isin(train_keys)
            n = int(dup.sum())
            if n:
                ex = frames[other].loc[dup, inputs[0]].astype(str).head(3).tolist()
                out.append({"level": "warn", "text": f"{n:,} {other} rows have the same input as a training row.", "examples": ex})
            else:
                out.append({"level": "ok", "text": f"No {other} row repeats a training input."})
        if group:
            tg = set(frames["train"][group].astype(str))
            leak = sum(int(frames[s][group].astype(str).isin(tg).sum()) for s in ("dev", "test"))
            out.append({"level": "warn" if leak else "ok",
                        "text": f"{leak:,} dev or test rows share a {group} with training." if leak else f"No {group} appears in more than one split."})
        if task == "classification":
            counts = frames["train"][target].astype(str).value_counts()
            small = counts[counts < 10]
            if len(small):
                out.append({"level": "warn", "text": f"{len(small)} labels have fewer than 10 training rows: {', '.join(small.index[:5])}."})
            else:
                out.append({"level": "ok", "text": f"Every label has at least {int(counts.min()):,} training rows."})
            unseen = set(frames["test"][target].astype(str)) - set(counts.index)
            if unseen:
                out.append({"level": "warn", "text": f"Test has labels never seen in training: {', '.join(sorted(unseen)[:5])}."})
        return out


GENERIC_FOLDERS = {"data", "dataset", "datasets", "raw", "processed", "splits", "jsonl", "csv", "input", "inputs"}


def default_name(target: Path) -> str:
    """A readable dataset name: the folder, plus its parent when the folder name says nothing (like data)."""
    if target.is_file():
        if target.stem.lower() not in GENERIC_FOLDERS | {"train", "training"}:
            return target.stem
        target = target.parent
    if target.name.lower() in GENERIC_FOLDERS and target.parent.name:
        return f"{target.parent.name} {target.name}"
    return target.name


def _carve(df: pd.DataFrame, frac: float, strat: str | None, group: str | None, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    frac = min(max(frac, 0.01), 0.9)
    if group and group in df.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        a, b = next(gss.split(df, groups=df[group].astype(str)))
        return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
    stratify = None
    if strat and strat in df.columns:
        y = df[strat].astype(str)
        if y.value_counts().min() >= 2:
            stratify = y
    a, b = train_test_split(df, test_size=frac, random_state=seed, stratify=stratify)
    return a.reset_index(drop=True), b.reset_index(drop=True)


def infer_task(col: pd.Series) -> str:
    x = col.dropna()
    if pd.api.types.is_bool_dtype(x) or not pd.api.types.is_numeric_dtype(x):
        return "classification"
    if pd.api.types.is_integer_dtype(x) and x.nunique() <= 20:
        return "classification"
    if x.nunique() <= 10:
        return "classification"
    return "regression"


def _kind(col: pd.Series) -> str:
    x = col.dropna()
    if len(x) == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(x):
        return "category"
    if pd.api.types.is_numeric_dtype(x):
        return "category" if (pd.api.types.is_integer_dtype(x) and x.nunique() <= 12) else "numeric"
    s = x.astype(str).head(2000)
    if s.str.startswith(("[", "{")).mean() > 0.8:
        return "complex"
    avg = s.str.len().mean()
    spaces = s.str.contains(" ").mean()
    if (avg > 24 and spaces > 0.5) or (x.nunique() > 0.5 * len(x) and spaces > 0.5):
        return "text"
    return "category" if x.nunique() <= max(50, 0.05 * len(x)) else "text"


def profile_frame(df: pd.DataFrame) -> dict:
    sample = df.sample(n=min(len(df), 50_000), random_state=0) if len(df) > 50_000 else df
    cols = []
    for name in df.columns:
        col = sample[name]
        kind = _kind(col)
        info: dict[str, Any] = {"name": name, "kind": kind, "missing": int(col.isna().sum()), "unique": int(col.nunique(dropna=True))}
        ex = col.dropna().astype(str).head(3).tolist()
        info["examples"] = [e[:120] for e in ex]
        if kind == "numeric":
            x = pd.to_numeric(col, errors="coerce")
            info["stats"] = {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean())}
        elif kind == "category":
            vc = col.dropna().astype(str).value_counts().head(12)
            info["top"] = [{"value": k, "count": int(v)} for k, v in vc.items()]
        elif kind == "text":
            words = col.dropna().astype(str).str.split().str.len()
            info["words"] = {"median": float(words.median()), "max": int(words.max())}
        cols.append(info)
    return {"columns": cols, "suggest": suggest_fields(cols)}


def suggest_fields(cols: list[dict]) -> dict:
    names = {c["name"].lower(): c for c in cols}
    short = {c["name"].split(".")[-1].lower(): c for c in cols}
    texts = [c for c in cols if c["kind"] == "text"]
    texts.sort(key=lambda c: (("text" in c["name"].lower()), c.get("words", {}).get("median", 0)), reverse=True)
    target = next((short[n]["name"] for n in TARGET_NAMES if n in short and short[n]["kind"] in ("category", "numeric")), None)
    if not target:
        cats = [c for c in cols if c["kind"] == "category" and c["unique"] >= 2 and c["name"].lower() not in SLICE_NAMES]
        target = cats[0]["name"] if cats else None
    slice_ = next((short[n]["name"] for n in SLICE_NAMES if n in short and short[n]["kind"] == "category" and short[n]["name"] != target), None)
    group = next((short[n]["name"] for n in GROUP_NAMES if n in short), None)
    if texts:
        inputs = [texts[0]["name"]]
    else:
        inputs = [c["name"] for c in cols if c["kind"] in ("numeric", "category") and c["name"] not in (target, slice_, group)]
    return {"inputs": inputs, "target": target, "slice": slice_, "group": group}
