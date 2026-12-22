"""Datasets: register from an upload or a linked path, cache, profile, split and check."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import Settings
from ..store import ACTOR, Workspace, now_iso, read_json, sha256_file, slugify, write_json
from .io import holds_text, is_supported, parse_labels, read_table, split_for

STANDARD_SPLITS = ("train", "dev", "test")
TARGET_NAMES = ("label", "labels", "target", "class", "y", "mode", "intent", "category", "outcome")
SLICE_NAMES = ("domain", "slice", "group", "source", "segment", "region")
GROUP_NAMES = ("conversation_id", "conversation", "session_id", "group_id", "thread_id", "user_id")


class DataError(ValueError):
    """A problem the user can fix (bad path, unsupported file, missing column)."""



def _count_lines(p: Path) -> int:
    with open(p, encoding="utf-8") as f:
        return sum(1 for _ in f)

def resolve_allowed(path_str: str, settings: Settings) -> Path:
    """Resolve a user path and refuse anything outside the allowed roots."""
    if not path_str.strip():
        raise DataError("Enter a folder or file path.")
    settings.refresh()
    p = Path(os.path.expandvars(path_str.strip().strip('"'))).expanduser()
    try:
        real = p.resolve(strict=True)
    except FileNotFoundError:
        raise DataError(f"Nothing exists at {p}.") from None
    for root in settings.allowed_roots:
        r = Path(root).resolve()
        if os.path.normcase(str(real)).startswith(os.path.normcase(str(r)).rstrip("\\/") + os.sep) or os.path.normcase(str(real)) == os.path.normcase(str(r)):
            return real
    raise DataError(f"{real} is outside the allowed folders. Open its folder in the Data source block, or with "
                    "msmf_add_folder.")


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:  # noqa: BLE001 - pyarrow raises several types for mixed object columns; store them as text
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
            if isinstance(m, dict) and {"id", "created", "columns", "files"} <= m.keys():
                out.append(self._summary(m))
        out.sort(key=lambda m: m["created"], reverse=True)
        return out

    def _summary(self, m: dict) -> dict:
        out = {k: m[k] for k in ("id", "name", "version", "created", "splits", "extra_sets", "rows", "license", "synthetic", "description") if k in m}
        out["source"] = {k: v for k, v in (m.get("source") or {}).items() if k in ("kind", "path", "repo", "url", "generator", "ref", "id")}
        out["skipped"] = len(m.get("skipped") or [])
        return out

    def get(self, dataset_id: str) -> dict:
        m = read_json(self.ws.dataset_dir(dataset_id) / "manifest.json")
        if not m:
            raise DataError(f"Dataset {dataset_id} does not exist.")
        return m

    # ---------- registration ----------
    def link(self, path_str: str, name: str | None = None, description: str = "", license: str | None = None) -> dict:
        target = resolve_allowed(path_str, self.settings)
        extra = {"description": description, "license": license}
        if target.is_dir() and not any(is_supported(p) for p in target.iterdir() if p.is_file()):
            from .download import image_table

            table = image_table(target)
            if table:
                staging = self._staging("images")
                files = []
                for split, rows in table.items():
                    pth = staging / f"{split}.jsonl"
                    pd.DataFrame(rows).to_json(pth, orient="records", lines=True, force_ascii=False)
                    files.append(pth)
                return self._register(files, name or default_name(target), {"kind": "link", "path": str(target), "layout": "image folders"},
                                      staging=staging, extra=extra)
        files = self._collect(target)
        return self._register(files, name or default_name(target), {"kind": "link", "path": str(target)}, extra=extra)

    def _staging(self, prefix: str) -> Path:
        d = self.ws.uploads / f"{prefix}-{os.getpid()}-{np.random.randint(1_000_000_000)}"
        d.mkdir(parents=True)
        return d

    def register_folder(self, folder: Path, files: list[Path], name: str, source: dict, extra: dict | None = None) -> dict:
        """Register files that MSMF wrote itself (generated or downloaded); the folder moves into the dataset."""
        return self._register(files, name, source, staging=folder, extra=extra)

    # ---------- drafts: rows written by an agent, a few thousand at a time ----------
    def draft_dir(self, draft: str) -> Path:
        return self.ws.root / "drafts" / slugify(draft, "draft")

    def write_rows(self, draft: str, split: str, rows: list[dict], replace: bool = False) -> dict:
        from .io import SPLIT_NAMES

        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            raise DataError("rows must be a non-empty list of objects, one per row, such as {\"text\": \"...\", \"label\": \"...\"}.")
        if len(rows) > 5000:
            raise DataError("Send at most 5,000 rows per call; call again to add more.")
        split = SPLIT_NAMES.get(split.lower(), split.lower())
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", split):
            raise DataError("split must be train, dev, test, or a short name for an extra evaluation set.")
        d = self.draft_dir(draft)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{split}.jsonl"
        mode = "w" if replace else "a"
        with open(path, mode, encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
        counts = {p.stem: _count_lines(p) for p in sorted(d.glob("*.jsonl"))}
        return {"draft": slugify(draft, "draft"), "splits": counts, "columns": sorted({k for r in rows for k in r})}

    def finalize_draft(self, draft: str, name: str | None = None, description: str = "", license: str | None = None,
                       synthetic: bool = True) -> dict:
        d = self.draft_dir(draft)
        files = sorted(d.glob("*.jsonl")) if d.exists() else []
        if not files:
            raise DataError(f"Draft {draft} has no rows. Add rows with msmf_write_rows first.")
        return self._register(files, name or draft, {"kind": "draft", "author": ACTOR.get()}, staging=d,
                              extra={"description": description, "license": license, "synthetic": synthetic})

    def delete(self, dataset_id: str) -> dict:
        d = self.ws.dataset_dir(dataset_id)
        if not (d / "manifest.json").exists():
            raise DataError(f"Dataset {dataset_id} does not exist.")
        if any(c["kind"] == "image" for c in self.get(dataset_id)["columns"]):
            heirs = [m["id"] for m in self.list() if (m.get("source") or {}).get("ref") == dataset_id]
            if heirs:
                raise DataError(f"{', '.join(heirs)} still uses the image files of {dataset_id}. Delete it first.")
        shutil.rmtree(d)
        return {"deleted": dataset_id}

    def upload(self, items: Iterable[tuple[str, Any]], name: str | None = None, extra: dict | None = None) -> dict:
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
        return self._register(paths, label, {"kind": "upload", "path": None}, staging=staging, extra=extra)

    def _collect(self, target: Path) -> list[Path]:
        if target.is_file():
            if not is_supported(target):
                raise DataError(f"{target.name} is not a supported file. Use CSV, TSV, JSONL, JSON or Parquet.")
            return [target]
        files = sorted(p for p in target.iterdir() if p.is_file() and is_supported(p))
        if not files:
            raise DataError(f"No CSV, TSV, JSONL, JSON or Parquet files in {target}.")
        return files

    def _register(self, files: list[Path], name: str, source: dict, staging: Path | None = None, extra: dict | None = None) -> dict:
        meta = dict(extra or {})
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
        moved = None
        if staging:  # uploads, drafts, downloads and generated files are kept inside the dataset folder
            raw = ddir / "raw"
            shutil.move(str(staging), str(raw))
            files = [raw / p.relative_to(staging) for p in files]
            moved = (str(staging), str(raw))

        frames: dict[str, list[pd.DataFrame]] = {}
        file_info, skipped = [], []
        for p, h in zip(files, hashes):
            try:
                df = read_table(p)
            except Exception as e:  # noqa: BLE001 - report which file failed and why
                if len(files) > 1:
                    skipped.append({"name": p.name, "reason": f"could not be read ({e})"})
                    continue
                shutil.rmtree(ddir, ignore_errors=True)
                raise DataError(f"Could not read {p.name}: {e}") from None
            if len(files) > 1 and len(df) < 2:
                skipped.append({"name": p.name, "reason": "holds a single record, not a table of rows"})
                continue
            if moved:  # file paths written while staging (downloaded images) now live under raw/
                for c in df.columns:
                    if holds_text(df[c]):
                        col = df[c]
                        hit = col.map(lambda v: isinstance(v, str) and v.startswith(moved[0]))
                        if hit.any():
                            df.loc[hit, c] = col[hit].map(lambda v: moved[1] + v[len(moved[0]):])
            split = split_for(p)
            frames.setdefault(split, []).append(df)
            file_info.append({"name": p.name, "path": str(p), "split": split, "rows": len(df),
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
            (splits if split in STANDARD_SPLITS else extra)[split] = len(df)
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
                splits, extra = {"pool": len(pool)}, {}

        base = "train" if "train" in splits else next(iter(splits))
        profile = profile_frame(pd.read_parquet(ddir / "cache" / f"{base}.parquet"))
        manifest = {
            "id": dataset_id, "name": name, "version": version, "created": now_iso(),
            "source": source, "fingerprint": sorted(hashes), "files": file_info, "skipped": skipped, "splits": splits, "extra_sets": extra,
            "rows": int(sum(splits.values()) + sum(extra.values())), "profile_split": base,
            "columns": profile["columns"], "suggest": profile["suggest"],
            "description": meta.get("description") or "", "license": meta.get("license") or source.get("license"),
            "synthetic": bool(meta.get("synthetic")),
        }
        report = ddir / "raw" / "generation_report.json"
        if report.exists():
            manifest["generation"] = read_json(report)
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

    def target_profile(self, dataset_id: str, target: str, task: str | None = None) -> dict:
        m = self.get(dataset_id)
        df = self.load(dataset_id, m["profile_split"])
        if target not in df.columns:
            raise DataError(f"Column {target} is not in this dataset.")
        col = df[target]
        task = task if task and task != "auto" else infer_task(col)
        if task == "multilabel":
            counts = col.dropna().map(parse_labels).explode().dropna().value_counts()
            return {"task": task, "classes": [{"label": k, "count": int(v)} for k, v in counts.items()], "missing": int(col.isna().sum())}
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

        def rows_of(s: str) -> pd.DataFrame:
            # Remember where each row lives in the dataset, so a mistake found later can be corrected at its source.
            df = self.load(dataset_id, s)
            return df.assign(_split=s, _row=np.arange(len(df)))

        if mode == "files":
            out = {s: rows_of(s) for s in STANDARD_SPLITS if s in m["splits"]}
            if "dev" not in out:
                out["train"], out["dev"] = _carve(out["train"], dev_frac, target if task == "classification" else None, group, seed)
                notes.append(f"No dev file, so {dev_frac:.0%} of training rows became the dev set.")
            if "test" not in out:
                out["train"], out["test"] = _carve(out["train"], test_frac / (1 - dev_frac), target if task == "classification" else None, group, seed + 1)
                notes.append("No test file, so part of the training rows became the test set.")
        else:
            parts = [rows_of(s) for s in ("pool", "train", "dev", "test") if s in m["splits"]]
            pool = pd.concat(parts, ignore_index=True)
            strat = target if task == "classification" else None
            rest, test = _carve(pool, test_frac, strat, group, seed)
            train, dev = _carve(rest, dev_frac / (1 - test_frac), strat, group, seed + 1)
            out = {"train": train, "dev": dev, "test": test}
            notes.append(f"Random split with seed {seed}: {len(train):,} train, {len(dev):,} dev, {len(test):,} test.")

        folds = int(split_cfg.get("folds") or 0)
        if folds >= 2:
            fold = int(split_cfg.get("fold") or 0)
            if fold >= folds:
                raise DataError(f"split.fold must be below split.folds ({folds}).")
            pool = pd.concat([out["train"], out["dev"]], ignore_index=True)
            out["train"], out["dev"] = _fold(pool, folds, fold, target if task == "classification" else None, group, seed)
            notes.append(f"Cross-validation fold {fold + 1} of {folds}: {len(out['train']):,} train, {len(out['dev']):,} dev. Test is unchanged.")

        needed = [c for c in (fields.get("inputs") or []) + [target] if c]
        unusable = []
        for name in m.get("extra_sets", {}):
            df = rows_of(name)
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
        out = self._split_counts(dataset_id, split_cfg)
        folds = int(split_cfg.get("folds") or 0)
        if folds >= 2:
            both = out["train"] + out["dev"]
            out["dev"] = round(both / folds)
            out["train"] = both - out["dev"]
        return out

    def _split_counts(self, dataset_id: str, split_cfg: dict) -> dict:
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
        task = fields.get("task")
        if not task or task == "auto":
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
                share = n / max(1, len(frames[other]))
                if other == "test":
                    out.append({"level": "block", "text": f"{n:,} test rows ({share:.0%}) have the same input as a training row, so the test "
                                "score would reward memory. Remove them from one side.", "examples": ex})
                else:
                    out.append({"level": "warn", "text": f"{n:,} dev rows ({share:.0%}) have the same input as a training row.", "examples": ex})
            else:
                out.append({"level": "ok", "text": f"No {other} row repeats a training input."})
        if group:
            tg = set(frames["train"][group].astype(str))
            leak = sum(int(frames[s][group].astype(str).isin(tg).sum()) for s in ("dev", "test"))
            out.append({"level": "warn" if leak else "ok",
                        "text": f"{leak:,} dev or test rows share a {group} with training." if leak else f"No {group} appears in more than one split."})
        text_in = next((c for c in inputs if c in frames["train"].columns and _kind(frames["train"][c]) == "text"), None)
        if text_in:
            near = _near_duplicates(frames["train"][text_in], {s: frames[s][text_in] for s in ("dev", "test")})
            for s_, (n, ex) in near.items():
                if n:
                    out.append({"level": "warn", "text": f"{n:,} {s_} rows are near-copies of a training row (same text with tiny changes). "
                                "Scores on {s_} will look better than on truly new text.".replace("{s_}", s_), "examples": ex})
        if task in ("classification", "multilabel"):
            tr = frames["train"]
            k = key(tr)
            conflict = tr.assign(_k=k).groupby("_k")[target].nunique()
            n_conf = int((conflict > 1).sum())
            if n_conf:
                out.append({"level": "warn", "text": f"{n_conf:,} training inputs appear with more than one label. Check them for label noise."})
            multi = task == "multilabel"
            labels_of = (lambda df: df[target].map(parse_labels).explode().dropna()) if multi else (lambda df: df[target].astype(str))
            counts = labels_of(tr).value_counts()
            if not len(counts):
                return out + [{"level": "block", "text": f"No labels were found in {target}."}]
            if len(counts) > 1 and counts.max() / max(1, counts.min()) >= 10:
                out.append({"level": "warn", "text": f"The labels are imbalanced: {counts.idxmax()} has {counts.max() / max(1, counts.min()):.0f} times "
                            f"the rows of {counts.idxmin()}. Keep class weights on, and judge by macro F1, not accuracy."})
            small = counts[counts < 10]
            if len(small):
                out.append({"level": "warn", "text": f"{len(small)} labels have fewer than 10 training rows: {', '.join(small.index[:5])}."})
            else:
                out.append({"level": "ok", "text": f"Every label has at least {int(counts.min()):,} training rows."})
            unseen = set(labels_of(frames["test"])) - set(counts.index)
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


def _fold(df: pd.DataFrame, folds: int, fold: int, strat: str | None, group: str | None, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    if len(df) < folds:
        raise DataError(f"{len(df)} rows are too few for {folds} folds.")
    if group and group in df.columns:
        parts = GroupKFold(n_splits=folds).split(df, groups=df[group].astype(str))
    elif strat and strat in df.columns and df[strat].astype(str).value_counts().min() >= folds:
        parts = StratifiedKFold(folds, shuffle=True, random_state=seed).split(df, df[strat].astype(str))
    else:
        parts = KFold(folds, shuffle=True, random_state=seed).split(df)
    a, b = list(parts)[fold]
    return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)


def infer_task(col: pd.Series) -> str:
    x = col.dropna()
    if holds_text(x) and len(x) and x.head(500).astype(str).str.match(r"\s*\[.*\]\s*$", flags=re.DOTALL).mean() > 0.9:
        return "multilabel"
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
    if s.str.lower().str.match(r".+\.(jpe?g|png|bmp|gif|webp|tiff?)$").mean() > 0.9:
        return "image"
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
    short = {c["name"].split(".")[-1].lower(): c for c in cols}
    texts = [c for c in cols if c["kind"] == "text"]
    texts.sort(key=lambda c: (("text" in c["name"].lower()), c.get("words", {}).get("median", 0)), reverse=True)
    target = next((short[n]["name"] for n in TARGET_NAMES if n in short and short[n]["kind"] in ("category", "numeric", "complex")), None)
    if not target:
        cats = [c for c in cols if c["kind"] == "category" and c["unique"] >= 2 and c["name"].lower() not in SLICE_NAMES]
        target = cats[0]["name"] if cats else None
    slice_ = next((short[n]["name"] for n in SLICE_NAMES if n in short and short[n]["kind"] == "category" and short[n]["name"] != target), None)
    group = next((short[n]["name"] for n in GROUP_NAMES if n in short), None)
    images = [c for c in cols if c["kind"] == "image"]
    if images:
        inputs = [images[0]["name"]]
    elif texts:
        inputs = [texts[0]["name"]]
    else:
        inputs = [c["name"] for c in cols if c["kind"] in ("numeric", "category") and c["name"] not in (target, slice_, group)]
    return {"inputs": inputs, "target": target, "slice": slice_, "group": group}


def _near_duplicates(train: pd.Series, others: dict[str, pd.Series], limit: float = 0.9, sample: int = 3000) -> dict:
    """Count dev/test texts that are near-copies (3-gram Jaccard >= limit) of a training text."""
    from .synthetic import NearDuplicateFilter, jaccard, normalise, shingles

    f = NearDuplicateFilter(1.0)
    texts = train.dropna().astype(str)
    if len(texts) > 60000:
        texts = texts.sample(60000, random_state=0)
    for t in texts:
        f.add(t)
    out = {}
    for name, col in others.items():
        col = col.dropna().astype(str)
        if len(col) > sample:
            col = col.sample(sample, random_state=0)
        n, ex = 0, []
        for t in col:
            if normalise(t) in f.exact:
                continue  # exact copies are reported by the duplicate check
            sh = shingles(t)
            cand: dict[int, int] = {}
            for g in list(sh)[:40]:
                for i in f.index.get(g, ())[:400]:
                    cand[i] = cand.get(i, 0) + 1
            best = max((i for i, h in cand.items() if h >= 3), key=lambda i: cand[i], default=None)
            if best is not None and jaccard(sh, f.kept[best]) >= limit:
                n += 1
                if len(ex) < 3:
                    ex.append(t[:160])
        out[name] = (n, ex)
    return out


def dataset_card(m: dict, label_profile: dict | None = None, target: str | None = None) -> str:
    """A datasheet in Markdown: where the data came from, its licence, size, columns and caveats."""
    src = m.get("source") or {}
    lines = [f"# Dataset card: {m['name']} (v{m['version']})", ""]
    if m.get("description"):
        lines += [m["description"], ""]
    lines += ["## Source", ""]
    kind = src.get("kind", "unknown")
    where = src.get("repo") or src.get("url") or src.get("path") or src.get("ref") or ""
    lines.append(f"- **Kind:** {kind}" + (f" ({src.get('generator')})" if src.get("generator") else ""))
    if where:
        lines.append(f"- **From:** {where}")
    if src.get("revision"):
        lines.append(f"- **Revision:** `{src['revision']}`")
    lines.append(f"- **Licence:** {m.get('license') or 'not stated. Check before sharing any model trained on it.'}")
    lines.append(f"- **Registered:** {m['created']} as `{m['id']}`")
    lines.append(f"- **Synthetic:** {'yes' if m.get('synthetic') or kind in ('synthetic', 'draft') else 'no'}")
    lines += ["", "## Size", "", "| Split | Rows |", "|---|---:|"]
    for k, v in {**m.get("splits", {}), **m.get("extra_sets", {})}.items():
        lines.append(f"| {k} | {v:,} |")
    lines += ["", "## Columns", "", "| Column | Kind | Unique | Missing | Examples |", "|---|---|---:|---:|---|"]
    for c in m.get("columns", []):
        ex = "; ".join(e.replace("|", "/")[:40] for e in c.get("examples", [])[:2])
        lines.append(f"| `{c['name']}` | {c['kind']} | {c['unique']:,} | {c['missing']:,} | {ex} |")
    if label_profile and label_profile.get("classes"):
        lines += ["", f"## Labels in `{target}`", "", "| Label | Rows |", "|---|---:|"]
        for c in label_profile["classes"][:40]:
            lines.append(f"| {c['label']} | {c['count']:,} |")
    gen = m.get("generation")
    if gen:
        lines += ["", "## How it was generated", "", f"- **Generator:** {gen.get('generator')}, seed {gen.get('seed')}"]
        if gen.get("model"):
            lines.append(f"- **LLM:** {gen['model']} at {gen.get('endpoint')}")
        if gen.get("rejected"):
            lines.append("- **Rejected while generating:** " + ", ".join(f"{k} {v}" for k, v in gen["rejected"].items()))
        for w in gen.get("warnings", []):
            lines.append(f"- ⚠️ {w}")
    if m.get("skipped"):
        lines += ["", "## Files left out", ""] + [f"- {s['name']}: {s['reason']}" for s in m["skipped"]]
    lines += ["", "## Caveats", ""]
    if m.get("synthetic") or kind in ("synthetic", "draft"):
        lines.append("- The data is synthetic. Scores measured on it say how well a model learned the generator, "
                     "not how it will do on real inputs. Keep a real evaluation set.")
    if not m.get("license"):
        lines.append("- No licence is recorded.")
    lines.append("- Check the splits for leakage with msmf_check_dataset before trusting test scores.")
    return "\n".join(lines) + "\n"
