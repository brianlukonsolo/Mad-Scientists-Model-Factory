"""The part of the Factory that people and agents share while working together: pipeline history, the activity log,
files in and out, corrections, releases, repeated training, and backups. Mixed into service.Factory."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from .config import restricted_by_env
from .data.datasets import DataError, resolve_allowed
from .data.io import holds_text, is_supported, parse_labels
from .models.spec import PipelineConfig
from .store import ACTOR, locked, next_number, now_iso, read_json, record, set_aside, slugify, write_json

STAGES = ("candidate", "production", "archived")
CHUNK = 200_000  # bytes per file read, so one answer stays a sensible size
NOT_SHARED = {".pt", ".pth", ".pkl", ".pickle", ".joblib"}  # training state and pickles never leave or enter
BACKUP_PARTS = ("datasets", "pipelines", "history", "runs", "sweeps")
KEEP_REVISIONS = 200


class PipelineConflict(ValueError):
    """Someone else saved the pipeline first. `current` holds what is stored now."""

    def __init__(self, message: str, current: dict):
        super().__init__(message)
        self.current = current


def changed_paths(a: Any, b: Any, prefix: str = "") -> list[dict]:
    """Every setting that differs between two configs, as dotted paths."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += changed_paths(a.get(k), b.get(k), f"{prefix}.{k}" if prefix else k)
        return out
    return [] if a == b else [{"path": prefix, "from": a, "to": b}]


class Workbench:
    # ================================================================================== activity
    def _log(self, action: str, kind: str, id: Any, text: str) -> None:
        record(self.ws, action, kind, id, text)

    def activity(self, limit: int = 50, by: str | None = None, kind: str | None = None, id: str | None = None) -> list[dict]:
        path = self.ws.root / "activity.jsonl"
        out = []
        for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (by and e["by"] != by) or (kind and e["kind"] != kind) or (id and str(e["id"]) != str(id)):
                continue
            out.append(e)
            if len(out) >= max(1, min(int(limit), 500)):
                break
        return out

    def changes(self) -> dict:
        """Small stamps the canvas polls to notice work done by agents, other tabs or other MSMF processes."""
        def stamp(paths) -> str:
            n, newest = 0, 0
            for p in paths:
                try:
                    newest = max(newest, p.stat().st_mtime_ns)
                    n += 1
                except FileNotFoundError:
                    continue
            return f"{n}:{newest}"

        root = self.ws.root
        return {"pipelines": stamp(self.ws.pipelines.glob("*.json")), "datasets": stamp(self.ws.datasets.glob("*/manifest.json")),
                "runs": self.runs.stamp(), "activity": stamp([root / "activity.jsonl"]), "releases": stamp([root / "releases.json"]),
                "folders": stamp([root / "folder_requests.json", root / "settings.json"])}

    # ================================================================================== pipeline history
    def _history_dir(self, pid: str) -> Path:
        return self.ws.root / "history" / slugify(pid)

    def _pipeline_lock(self, pid: str):
        return locked(self.ws.locks / f"pipeline-{slugify(pid)}.lock")

    def _snapshot(self, doc: dict, note: str = "", autosave: bool = False) -> None:
        d = self._history_dir(doc["id"])
        d.mkdir(parents=True, exist_ok=True)
        old = sorted(d.glob("*.json"))
        last = read_json(old[-1]) if old else None
        if autosave and last and last.get("autosave") and last["by"] == ACTOR.get() and doc["revision"] - 1 == last["revision"]:
            age = (datetime.fromisoformat(doc["updated"]) - datetime.fromisoformat(last["started"])).total_seconds()
            if age < 60:  # typing on the canvas saves every moment; keep one entry per minute of it
                old.pop().unlink(missing_ok=True)
                started = last["started"]
            else:
                started = doc["updated"]
        else:
            started = doc["updated"]
        write_json(d / f"{doc['revision']:06d}.json", {"revision": doc["revision"], "saved": doc["updated"], "started": started, "by": ACTOR.get(),
                                                       "note": note, "autosave": autosave, "name": doc["name"], "config": doc["config"]})
        for p in old[:-KEEP_REVISIONS]:
            p.unlink(missing_ok=True)

    def _last_revision(self, pid: str) -> int:
        files = sorted(self._history_dir(pid).glob("*.json"))
        return int(files[-1].stem) if files else 0

    def pipeline_history(self, pid: str, limit: int = 30) -> list[dict]:
        """Saved versions, newest first, each with what changed since the one before."""
        recs = [read_json(p) for p in sorted(self._history_dir(pid).glob("*.json"))[-(max(1, min(int(limit), 200)) + 1):]]
        recs = [r for r in recs if isinstance(r, dict) and "config" in r]
        if not recs:
            doc = self.get_pipeline(pid)  # raises for an unknown id
            return [{"revision": doc["revision"], "saved": doc.get("updated"), "by": "msmf", "note": "Saved before history was kept.", "changes": []}]
        out = []
        for i, r in enumerate(recs):
            diff = changed_paths(recs[i - 1]["config"], r["config"]) if i else []
            out.append({"revision": r["revision"], "saved": r["saved"], "by": r["by"], "note": r["note"], "name": r["name"], "changes": diff[:20]})
        return out[::-1][:int(limit)]

    def deleted_pipelines(self) -> list[dict]:
        out = []
        for d in sorted((self.ws.root / "history").glob("*")):
            files = sorted(d.glob("*.json"))
            if files and not self._pipeline_path(d.name).exists():
                r = next((r for r in map(read_json, reversed(files)) if isinstance(r, dict) and "name" in r), None)
                if not r:
                    continue
                out.append({"id": d.name, "name": r["name"], "revision": r["revision"], "saved": r["saved"]})
        return out

    def restore_pipeline(self, pid: str, revision: int | None = None) -> dict:
        """Bring back an earlier revision (as a new one), or a deleted pipeline."""
        exists = self._pipeline_path(pid).exists()
        if revision is None:
            if exists:
                raise ValueError("Say which revision to restore; msmf_pipeline_history lists them.")
            revision = self._last_revision(pid)
        rec = read_json(self._history_dir(pid) / f"{int(revision):06d}.json")
        if not rec:
            raise ValueError(f"Pipeline {pid} has no saved revision {revision}. msmf_pipeline_history lists them.")
        with self._pipeline_lock(pid):
            old = read_json(self._pipeline_path(pid)) or {}
            doc = self._normal({"id": slugify(pid), "name": rec["name"], "config": rec["config"], "layout": old.get("layout", {}),
                                "revision": self._last_revision(pid) + 1, "updated": now_iso(), "updated_by": ACTOR.get()})
            write_json(self._pipeline_path(pid), doc)
            self._snapshot(doc, f"Restored revision {revision}")
        self._log("restored", "pipeline", doc["id"], f"Restored {doc['name']} to revision {revision}")
        return doc

    # ================================================================================== files in
    def browse(self, path: str | None = None) -> dict:
        """List the data folders MSMF may read."""
        self.settings.refresh()
        if not path:
            return {"path": None, "parent": None, "entries": [{"name": r, "path": r, "kind": "folder"} for r in self.settings.allowed_roots]}
        p = resolve_allowed(path, self.settings)
        if p.is_file():
            p = p.parent
        entries = []
        try:
            for c in sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
                if c.name.startswith("."):
                    continue
                if c.is_dir():
                    entries.append({"name": c.name, "path": str(c), "kind": "folder"})
                elif is_supported(c):
                    entries.append({"name": c.name, "path": str(c), "kind": "file", "bytes": c.stat().st_size})
        except PermissionError:
            raise DataError(f"No permission to read {p}.") from None
        parent = None
        try:
            resolve_allowed(str(p.parent), self.settings)
            parent = str(p.parent) if p.parent != p else None
        except ValueError:
            pass
        return {"path": str(p), "parent": parent, "entries": entries[:500], "data_files": sum(1 for e in entries if e["kind"] == "file")}

    def upload_dataset(self, items, name: str | None = None, description: str = "", license: str | None = None) -> dict:
        m = self.datasets.upload(items, name, {"description": description, "license": license})
        self._log("added", "dataset", m["id"], f"Uploaded {m['name']}: {m['rows']:,} rows")
        return m

    def upload_file(self, filename: str, content: str, encoding: str = "text", upload: str = "upload", append: bool = False,
                    finish: bool = True, name: str | None = None, description: str = "", license: str | None = None) -> dict:
        """Receive a file in the call itself, in pieces if needed. Data files become a dataset, a backup zip a backup."""
        from .data.download import max_bytes

        safe = PurePosixPath(str(filename).replace("\\", "/")).name
        is_zip = safe.lower().endswith(".zip")
        if safe.startswith(".") or not (is_zip or is_supported(Path(safe))):
            raise ValueError(f"{safe!r} is not a supported file. Send CSV, TSV, JSONL, JSON or Parquet, or a workspace backup .zip.")
        if encoding == "base64":
            try:
                data = base64.b64decode(content, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("content is not valid base64.") from None
        elif encoding == "text":
            data = content.encode("utf-8")
        else:
            raise ValueError("encoding must be text or base64.")
        folder = self.ws.uploads / "incoming" / slugify(upload, "upload")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / safe
        if append and not path.exists():
            raise ValueError(f"There is no {safe} in upload {upload} to append to. Send the first piece with append=false.")
        size = (path.stat().st_size if append else 0) + len(data)
        if size > max_bytes():
            raise ValueError("The upload passed the size limit (MSMF_DOWNLOAD_MAX_GB).")
        with open(path, "ab" if append else "wb") as f:
            f.write(data)
        out = {"upload": slugify(upload, "upload"), "files": {p.name: p.stat().st_size for p in sorted(folder.iterdir())}}
        if not finish:
            return {**out, "next": "Send the next piece with append=true, or another file; set finish=true on the last call."}
        if is_zip:
            with open(path, "rb") as f:
                res = self.upload_backup(safe, f)
            shutil.rmtree(folder, ignore_errors=True)
            return res
        files = sorted(p for p in folder.iterdir() if is_supported(p))
        label = name or (files[0].stem if len(files) == 1 else upload)
        m = self.datasets.register_folder(folder, files, label, {"kind": "upload", "path": None}, extra={"description": description, "license": license})
        self._log("added", "dataset", m["id"], f"Uploaded {m['name']}: {m['rows']:,} rows")
        return {**self.datasets._summary(m), "suggest": m.get("suggest"), "next": f"msmf_check_dataset('{m['id']}'), then msmf_create_pipeline."}

    def list_drafts(self) -> list[dict]:
        root = self.ws.root / "drafts"
        out = []
        for d in sorted(root.iterdir()) if root.exists() else []:
            files = sorted(d.glob("*.jsonl"))
            if files:
                splits = {}
                for p in files:
                    with open(p, encoding="utf-8") as f:
                        splits[p.stem] = sum(1 for _ in f)
                with open(files[0], encoding="utf-8") as f:
                    first = json.loads(f.readline())
                out.append({"draft": d.name, "splits": splits, "columns": list(first)})
        return out

    # ---------- rights: the same for people and agents, unless a person turns the restriction on ----------
    def refuse_if_restricted(self, what: str) -> None:
        if ACTOR.get() == "agent" and self.settings.agents_restricted():
            raise ValueError(f"Agents are restricted in this workspace, so only a person can {what}. A person can lift this in the canvas's Workspace tab.")

    def restrict_agents(self, on: bool) -> dict:
        """The one switch only people hold: a restriction that agents could lift would not be one."""
        if ACTOR.get() == "agent":
            raise ValueError("Only a person can change this switch.")
        if not on and restricted_by_env():
            raise ValueError("MSMF_RESTRICT_AGENTS=on is set, so remove it and restart MSMF first.")
        self.settings.refresh()
        self.settings.restrict_agents = bool(on)
        self.settings.save()
        self._log("changed", "settings", "agents", "Restricted agents" if on else "Gave agents the same rights as people")
        return {"agents_restricted": self.settings.agents_restricted()}

    # ---------- speech ----------
    def voices(self) -> dict:
        return self.speaker.info()

    def speech(self, text: str, voice: str | None = None, speed: float = 1.0) -> Path:
        return self.speaker.speak(text, voice, speed)

    # ---------- course ----------
    def course(self, lesson: str | None = None) -> dict:
        from . import course

        return course.lesson(lesson) if lesson else course.outline()

    def course_text(self, lesson: str) -> dict:
        from . import course

        return {"lesson": lesson, "text": course.lesson_text(lesson)}

    def start_practice(self, lesson: str | None = None, step: int = 0) -> dict:
        """The course's small practice project. It is made once, and repaired if a part of it is missing or damaged. With a lesson, its
        settings are put back to what that lesson expects before the given step; the settings it had stay in its history."""
        from . import course
        from .course import practice
        from .service import deep_merge

        want = practice.state(course.lesson(lesson), step) if lesson else None
        with locked(self.ws.locks / "practice.lock"):
            mine = re.compile(rf"{re.escape(slugify(practice.NAME))}(-\d+)?")
            doc = next((p for p in self.list_pipelines() if mine.fullmatch(p["id"])), None)
            created = doc is None
            used = doc["config"].get("dataset_id") if doc else None
            ds = used if used and not want and self._loads(used) else self._practice_dataset()
            if doc is None:
                doc = self.create_pipeline(practice.NAME, ds, **practice.PIPELINE)
            if want or used not in (ds, None):
                fresh = PipelineConfig(**deep_merge({"name": doc["name"], "description": practice.PIPELINE["description"], "dataset_id": ds},
                                                    want or practice.state())).model_dump()
                doc = self.update_pipeline(doc["id"], config=fresh, note=f"Set up for the lesson {lesson}" if lesson else "Repaired")
        run = next((r["id"] for r in self.runs.list() if r["pipeline_id"] == doc["id"] and r["status"] == "done"
                    and (((r["summary"] or {}).get("sets") or {}).get("test") or {}).get("accuracy", 0) >= practice.GOOD), None)
        return {"id": doc["id"], "dataset_id": ds, "created": created, "run": run}

    def _loads(self, dataset_id: str) -> bool:
        try:
            m = self.datasets.get(dataset_id)
            return all(len(self.datasets.load(dataset_id, s)) == n for s, n in m["splits"].items())
        except Exception:  # noqa: BLE001 - whatever is wrong with it, the answer is no
            return False

    def _practice_dataset(self) -> str:
        """The first version of the practice data that can be read. It is written again when there is none."""
        from .course import practice

        ids = sorted((p.name for p in self.ws.datasets.glob(f"{practice.DATASET}-v*")), key=lambda n: (len(n), n))
        good = next((i for i in ids if self._loads(i)), None)
        if good:
            return good
        for i in ids:  # the same rows would only find the damaged version again
            set_aside(self.ws.dataset_dir(i), self.ws.root / "damaged")
        for split, rows in practice.rows().items():
            self.write_rows(practice.DATASET, split, rows, replace=True)
        return self.finalize_dataset(practice.DATASET, practice.DATASET, "Made-up customer messages for the Learn course. A few dev labels are wrong on purpose.",
                                     "CC0-1.0")["id"]

    def save_plugin(self, name: str, code: str) -> dict:
        from . import plugins

        self.refuse_if_restricted("add or change plugin code")
        with locked(self.ws.locks / "plugins.lock"):
            res = plugins.save(self.ws.root, name, code)
        self._log("saved", "plugin", res["name"], f"Saved custom model {res['name']}")
        return {**res, "next": f"Use it with model.template='plugin' and model.plugin='{res['name']}'. msmf_estimate(dry_run=true) runs it once to check it."}

    def get_plugin(self, name: str) -> dict:
        from . import plugins

        p = next((p for p in plugins.list_plugins(self.ws.root) if name in (p["name"], Path(p["file"]).stem)), None)
        if not p:
            raise ValueError(f"No plugin {name!r}. msmf_list_model_types lists them.")
        return {**p, "code": Path(p["path"]).read_text(encoding="utf-8")}

    def delete_plugin(self, name: str) -> dict:
        from . import plugins

        self.refuse_if_restricted("delete plugin code")
        res = plugins.remove(self.ws.root, name)
        self._log("deleted", "plugin", name, f"Deleted custom model {name}")
        return res

    # ---------- folders ----------
    @property
    def _requests_file(self) -> Path:
        return self.ws.root / "folder_requests.json"

    def folder_requests(self, status: str | None = None) -> list[dict]:
        return [r for r in read_json(self._requests_file, []) if not status or r["status"] == status][::-1]

    def add_folder(self, path: str, reason: str = "") -> dict:
        """Open a folder at once, or ask a person when agents are restricted."""
        p = Path(path).expanduser()
        if not p.is_absolute() or not p.is_dir():
            raise ValueError(f"{path} is not a folder MSMF can see. In Docker, it must be mounted first (MSMF_DATA_DIR in .env).")
        real = str(p.resolve())
        if not (ACTOR.get() == "agent" and self.settings.agents_restricted()):
            self.settings.refresh()
            if real not in self.settings.allowed_roots:
                self.set_allowed_roots([*self.settings.allowed_roots, real])
            return {"path": real, "status": "approved", "allowed_roots": self.settings.allowed_roots}
        with locked(self.ws.locks / "folders.lock"):
            reqs = read_json(self._requests_file, [])
            same = next((r for r in reqs if r["path"] == real and r["status"] == "pending"), None)
            if not same:
                same = {"id": max((r["id"] for r in reqs), default=0) + 1, "path": real, "reason": str(reason)[:500], "by": ACTOR.get(),
                        "status": "pending", "created": now_iso()}
                write_json(self._requests_file, [*reqs, same][-200:])
                self._log("asked", "folder", same["id"], f"Asked to read {real}: {same['reason']}")
        return {**same, "next": "Agents are restricted here, so a person approves or declines this on the canvas. msmf_status shows pending requests and the allowed folders."}

    def remove_folder(self, path: str) -> dict:
        self.settings.refresh()
        real = str(Path(path).expanduser().resolve())
        if real not in self.settings.allowed_roots and path not in self.settings.allowed_roots:
            raise ValueError(f"{path} is not one of the open folders: {', '.join(self.settings.allowed_roots)}.")
        return self.set_allowed_roots([r for r in self.settings.allowed_roots if r not in (real, path)])

    def decide_folder(self, request_id: int, approve: bool) -> dict:
        """Answer a request made while agents were restricted."""
        self.refuse_if_restricted("approve a folder")
        with locked(self.ws.locks / "folders.lock"):
            reqs = read_json(self._requests_file, [])
            r = next((r for r in reqs if r["id"] == int(request_id) and r["status"] == "pending"), None)
            if not r:
                raise ValueError(f"There is no pending folder request {request_id}.")
            if approve:
                self.settings.refresh()
                if r["path"] not in self.settings.allowed_roots:
                    self.set_allowed_roots([*self.settings.allowed_roots, r["path"]])
            r.update(status="approved" if approve else "declined", decided=now_iso())
            write_json(self._requests_file, reqs)
        self._log(r["status"], "folder", r["id"], f"{r['status'].capitalize()} reading {r['path']}")
        return r

    # ================================================================================== corrections
    def correct_dataset(self, dataset_id: str, changes: list[dict], target: str | None = None, name: str | None = None,
                        description: str = "") -> dict:
        """Fix labels or cells, or drop rows, and register the result as the next version. The original stays as it was."""
        m = self.datasets.get(dataset_id)
        target = target or (m.get("suggest") or {}).get("target")
        if not changes or not isinstance(changes, list):
            raise ValueError('changes must list what to fix, such as [{"split": "test", "row": 4, "label": "billing"}].')
        frames = {s: self.datasets.load(dataset_id, s) for s in [*m["splits"], *(m.get("extra_sets") or {})]}
        drops: dict[str, set] = {}
        cells = 0
        for c in changes:
            split = c.get("split") or m["profile_split"]
            if split not in frames:
                raise ValueError(f"{dataset_id} has no split {split!r}. It has {', '.join(frames)}.")
            df, row = frames[split], int(c.get("row", -1))
            if not 0 <= row < len(df):
                raise ValueError(f"Row {c.get('row')} is not in {split}, which has rows 0 to {len(df) - 1}.")
            if c.get("drop"):
                drops.setdefault(split, set()).add(row)
                continue
            values = dict(c.get("set") or {})
            if "label" in c:
                if not target:
                    raise ValueError("Say which column holds the label with target.")
                values[target] = c["label"]
            if not values:
                raise ValueError('Each change needs "label", "set": {column: value}, or "drop": true.')
            for col, v in values.items():
                if col not in df.columns:
                    raise ValueError(f"{split} has no column {col}. Columns: {', '.join(df.columns)}.")
                if df[col].map(lambda x: hasattr(x, "__len__") and not isinstance(x, (str, dict))).any():  # a column of lists
                    v = parse_labels(v)
                elif pd.api.types.is_numeric_dtype(df[col]) and not isinstance(v, bool):
                    try:
                        v = float(v)
                    except (TypeError, ValueError):
                        raise ValueError(f"{col} holds numbers, so {v!r} does not fit.") from None
                    if pd.api.types.is_integer_dtype(df[col]) and v.is_integer():
                        v = int(v)
                    else:
                        df[col] = df[col].astype(float)
                elif isinstance(v, (list, dict)):
                    v = json.dumps(v, ensure_ascii=False)
                df.at[row, col] = v
                cells += 1
        staging = self.datasets._staging("corrected")
        files = []
        for s, df in frames.items():
            df = df.drop(index=list(drops.get(s, ())))
            p = staging / f"{s}.parquet"
            df.to_parquet(p, index=False)
            files.append(p)
        write_json(staging / "corrections.json", {"from": dataset_id, "by": ACTOR.get(), "when": now_iso(), "changes": changes})
        dropped = sum(map(len, drops.values()))
        text = f"{cells} cells corrected and {dropped} rows dropped from {dataset_id}"
        new = self.datasets.register_folder(staging, files, name or m["name"], {"kind": "corrected", "ref": dataset_id},
                                            extra={"description": description or m.get("description") or "", "license": m.get("license"),
                                                   "synthetic": m.get("synthetic")})
        self._log("added", "dataset", new["id"], text)
        return {**self.datasets._summary(new), "from": dataset_id, "cells_changed": cells, "rows_dropped": dropped,
                "next": f"Point the pipeline at it: msmf_update_pipeline(id, {{\"dataset_id\": \"{new['id']}\"}}), then train again. "
                        "Scores on corrected test rows are not comparable with scores on the old ones."}

    # ================================================================================== runs
    def apply_run(self, run_id: int, pipeline_id: str | None = None, name: str | None = None) -> dict:
        """Put a run's exact settings into a pipeline (or a new one). This is also how a sweep's winner is adopted."""
        r = self.get_run_full(run_id)
        cfg = r["config"]
        if pipeline_id:
            cur = self.get_pipeline(pipeline_id)
            cfg = {**cfg, "name": name or cur["name"]}
            doc = self.update_pipeline(pipeline_id, config=cfg, note=f"Settings of run {run_id}")
        else:
            doc = self.save_pipeline_doc(name or r["name"], {**cfg, "name": name or r["name"]}, note=f"Settings of run {run_id}")
        return doc

    def resume_run(self, run_id: int, epochs: int | None = None) -> dict:
        """Continue a stopped, interrupted or failed run from its last completed epoch."""
        r = self.get_run_full(run_id)
        if r["status"] in ("queued", "running"):
            raise ValueError(f"Run {run_id} is already {r['status']}.")
        if r["status"] == "done":
            raise ValueError(f"Run {run_id} finished, so there is nothing to resume. To train longer, copy its settings with msmf_apply_run, "
                             "raise train.epochs and train again.")
        self.datasets.get(r["dataset_id"])
        cfg = r["config"]
        state = self.ws.run_dir(int(run_id)) / "checkpoints" / "state.pt"
        done = int((r.get("progress") or {}).get("epoch") or 0) if state.exists() else 0
        if epochs is not None:
            if int(epochs) <= done:
                raise ValueError(f"Run {run_id} has already completed {done} epochs; give a larger total.")
            cfg = {**cfg, "train": {**cfg["train"], "epochs": int(epochs)}}
        r = self.runs.resume(int(run_id), self._resolve_config(None, cfg, None))
        self.predictor.forget(str(self.ws.run_dir(int(run_id))))
        self._log("resumed", "run", run_id, f"Resumed {r['name']} " + (f"after epoch {done}" if done else "from the start"))
        return {**self._run_brief(r), "resumes_after_epoch": done}

    def annotate_run(self, run_id: int, notes: str | None = None, starred: bool | None = None) -> dict:
        self.get_run_full(run_id)
        path = self.ws.run_dir(int(run_id)) / "notes.json"  # apart from run.json, which the training process writes
        cur = read_json(path, {})
        if notes is not None:
            cur["notes"] = str(notes)[:5000]
        if starred is not None:
            cur["starred"] = bool(starred)
        write_json(path, cur)
        self._log("noted", "run", run_id, f"Notes on run {run_id}")
        return {"run_id": int(run_id), "notes": cur.get("notes", ""), "starred": bool(cur.get("starred"))}

    def get_log(self, kind: str, id: str, lines: int = 200, contains: str | None = None) -> dict:
        """The end of a run's or job's log, with its full error text."""
        if kind == "run":
            self.get_run_full(int(id))
            folder = self.ws.run_dir(int(id)) / "logs"
            log, err = folder / "train.log", folder / "error.txt"
        elif kind == "job":
            if not self.jobs.get(id):
                raise ValueError(f"No job {id}. Call msmf_list_jobs.")
            log, err = self.jobs.job_dir(id) / "log.txt", self.jobs.job_dir(id) / "error.txt"
        else:
            raise ValueError("kind must be run or job.")
        rows = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
        if contains:
            rows = [r for r in rows if contains.lower() in r.lower()]
        lines = max(1, min(int(lines), 2000))
        return {"kind": kind, "id": id, "total_lines": len(rows), "log": "\n".join(r[:2000] for r in rows[-lines:]),
                "error": err.read_text(encoding="utf-8", errors="replace")[-20000:] if err.exists() else None}

    # ---------- files out ----------
    def run_files(self, run_id: int) -> list[dict]:
        self.get_run_full(run_id)
        base = self.ws.run_dir(int(run_id))
        return [{"name": p.relative_to(base).as_posix(), "bytes": p.stat().st_size} for p in sorted(base.rglob("*"))
                if p.is_file() and not p.name.startswith(".") and p.suffix not in NOT_SHARED and p.name not in ("STOP",) and p.suffix != ".tmp"]

    def run_file(self, run_id: int, name: str) -> Path:
        self.get_run_full(run_id)
        base = self.ws.run_dir(int(run_id)).resolve()
        p = (base / name).resolve()
        if base not in p.parents or not p.is_file() or p.suffix in NOT_SHARED:
            raise ValueError(f"Run {run_id} has no file {name}. msmf_list_run_files lists them.")
        return p

    def read_run_file(self, run_id: int, name: str, offset: int = 0, length: int = 60_000) -> dict:
        p = self.run_file(run_id, name)
        size, offset = p.stat().st_size, max(0, int(offset))
        with open(p, "rb") as f:
            f.seek(offset)
            data = f.read(max(1, min(int(length), CHUNK)))
        out = {"run_id": int(run_id), "name": name, "bytes": size, "offset": offset, "next_offset": offset + len(data),
               "end": offset + len(data) >= size}
        if offset == 0:
            with open(p, "rb") as f:
                out["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        if b"\x00" not in data:
            for cut in range(4):  # a chunk may end inside a character
                try:
                    text = data[:len(data) - cut].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if text or not data:
                    return {**out, "next_offset": offset + len(data) - cut, "end": offset + len(data) - cut >= size, "encoding": "text", "content": text}
        return {**out, "encoding": "base64", "content": base64.b64encode(data).decode()}

    def predict_dataset(self, run_id: int | None = None, dataset_id: str | None = None, split: str | None = None, path: str | None = None,
                        format: str = "csv", threshold: float | None = None, model: str | None = None) -> dict:
        run_id = self._run_ref(run_id, model)
        self._done_run(run_id)
        if bool(dataset_id) == bool(path):
            raise ValueError("Give either dataset_id (with an optional split) or path, a data file in an allowed folder.")
        if format not in ("csv", "jsonl", "parquet"):
            raise ValueError("format must be csv, jsonl or parquet.")
        if dataset_id:
            m = self.datasets.get(dataset_id)
            split = split or m["profile_split"]
            if split not in {**m["splits"], **(m.get("extra_sets") or {})}:
                raise ValueError(f"{dataset_id} has no split {split!r}.")
            label = f"{dataset_id}-{split}"
        else:
            label = resolve_allowed(path, self.settings).stem
        name = f"{slugify(label, 'rows')}-{next_number(self.ws.root / 'prediction_counter.json')}"
        job = self.jobs.submit_process("predict", {"run_dir": str(self.ws.run_dir(run_id)), "name": name, "threshold": threshold,
                                                   "dataset_id": dataset_id, "split": split, "path": path, "fmt": format},
                                       title=f"Predict {label} with run {run_id}")
        return self._job_brief(job, "Poll msmf_get_job. The result names the file; read it with msmf_read_run_file or download it on the canvas.")

    # ---------- repeats ----------
    def repeat_training(self, pipeline_id: str, seeds: int = 3, folds: int = 0) -> dict:
        from .train.repeat import run_repeat

        base = self._resolve_config(pipeline_id, None, None)
        seeds, folds = int(seeds), int(folds)
        if not 1 <= seeds <= 10 or not (folds == 0 or 2 <= folds <= 20):
            raise ValueError("seeds goes from 1 to 10, and folds is 0 (off) or 2 to 20.")
        n = seeds * max(1, folds)
        if not 2 <= n <= 30:
            raise ValueError("seeds times folds must come to between 2 and 30 runs.")
        self._check_trainable(base)
        what = " × ".join(([f"{seeds} seeds"] if seeds > 1 else []) + ([f"{folds} folds"] if folds else []))
        job = self.jobs.submit("repeat", {"pipeline_id": pipeline_id, "seeds": seeds, "folds": folds},
                               lambda ctx: run_repeat(ctx, self, base, pipeline_id, seeds, folds), title=f"Train {base['name']}: {what}")
        self._log("started", "job", job["id"], f"Training {base['name']} over {what}")
        return {**self._job_brief(job, f"This trains {n} runs one after another. The result holds the mean and spread of every score."), "runs": n}

    def sweep_space(self, pipeline_id: str) -> dict:
        from .train.sweep import default_space

        return default_space(self.get_pipeline(pipeline_id)["config"]["model"]["template"])

    # ================================================================================== releases
    @property
    def _releases_file(self) -> Path:
        return self.ws.root / "releases.json"

    def _releases(self) -> list[dict]:
        return read_json(self._releases_file, {}).get("releases", [])

    def list_releases(self, model: str | None = None) -> list[dict]:
        rows = [r for r in self._releases() if not model or r["model"] == slugify(model)]
        return [{**r, "run_status": (self.runs.get(r["run_id"]) or {}).get("status", "deleted")} for r in reversed(rows)]

    def _production(self, rows: list[dict], model: str) -> dict | None:
        return next((r for r in rows if r["model"] == model and r["stage"] == "production"), None)

    def _run_ref(self, run_id: int | None, model: str | None) -> int:
        """A run id, or the run behind a released model's name."""
        if run_id is not None:
            return int(run_id)
        if not model:
            raise ValueError("Give a run_id, or the name of a released model.")
        r = self._production(self._releases(), slugify(model))
        if not r:
            raise ValueError(f"No model called {model} is in production. msmf_list_releases shows what is released.")
        return r["run_id"]

    def release_model(self, model: str, run_id: int, stage: str = "candidate", notes: str = "", force: bool = False) -> dict:
        """Name a run as a version of a model and set its stage. One version per model is in production."""
        run = self._done_run(run_id)
        name = slugify(model, "model")
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {', '.join(STAGES)}.")
        failed = [g["text"] for g in ((run.get("summary") or {}).get("gates") or {}).get("results", []) if not g["passed"]]
        if stage == "production" and failed and not force:
            raise ValueError(f"Run {run_id} fails its gates ({'; '.join(failed)}), so it was not put in production. Use force=true to do it anyway.")
        with locked(self.ws.locks / "releases.lock"):
            rows = self._releases()
            rec = next((r for r in rows if r["model"] == name and r["run_id"] == int(run_id)), None)
            if not rec:
                rec = {"model": name, "version": max((r["version"] for r in rows if r["model"] == name), default=0) + 1, "run_id": int(run_id),
                       "stage": None, "notes": "", "created": now_iso(), "history": []}
                rows.append(rec)
            if stage == "production":
                cur = self._production(rows, name)
                if cur and cur is not rec:
                    self._stage(cur, "archived", f"Replaced by version {rec['version']}")
            self._stage(rec, stage, notes)
            write_json(self._releases_file, {"releases": rows})
        self.model_card(int(run_id))
        self._log("released", "model", name, f"{name} version {rec['version']} (run {run_id}) is now {stage}")
        return rec

    @staticmethod
    def _stage(rec: dict, stage: str, notes: str) -> None:
        now = now_iso()
        rec["history"].append({"stage": stage, "when": now, "by": ACTOR.get(), "notes": notes})
        rec.update(stage=stage, updated=now, by=ACTOR.get())
        if notes:
            rec["notes"] = notes

    def rollback_model(self, model: str, notes: str = "") -> dict:
        """Put the version that was in production before the current one back in production."""
        name = slugify(model)
        with locked(self.ws.locks / "releases.lock"):
            rows = self._releases()
            cur = self._production(rows, name)

            def last_live(r: dict) -> str:
                return max((h["when"] for h in r["history"] if h["stage"] == "production"), default="")

            before = [r for r in rows if r["model"] == name and r is not cur and last_live(r) and self.runs.get(r["run_id"])
                      and (cur is None or r["version"] < cur["version"])]
            if not before:
                raise ValueError(f"{name} has no earlier production version to go back to.")
            prev = max(before, key=lambda r: (last_live(r), r["version"]))
            if cur:
                self._stage(cur, "archived", notes or f"Rolled back to version {prev['version']}")
            self._stage(prev, "production", notes or "Rolled back to this version")
            write_json(self._releases_file, {"releases": rows})
        for r in (cur, prev):
            if r and self.runs.get(r["run_id"]):
                self.model_card(r["run_id"])
        self._log("rolled back", "model", name, f"{name} is back on version {prev['version']} (run {prev['run_id']})")
        return prev

    # ================================================================================== backups
    @property
    def _backups(self) -> Path:
        d = self.ws.root / "backups"
        d.mkdir(exist_ok=True)
        return d

    def list_backups(self) -> list[dict]:
        out = []
        for p in sorted(self._backups.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta = read_json(p.with_suffix(".json"), {})
            out.append({"name": p.name, "bytes": p.stat().st_size, "created": meta.get("created"), "contents": meta.get("contents")})
        return out

    def backup_file(self, name: str) -> Path:
        p = (self._backups / PurePosixPath(name).name).resolve()
        if p.suffix != ".zip" or not p.is_file():
            raise ValueError(f"There is no backup called {name}.")
        return p

    def backup_workspace(self, datasets: list[str] | None = None, pipelines: list[str] | None = None, runs: list[int] | None = None) -> dict:
        """Zip datasets, pipelines, runs and releases. Give lists to move only some; give none for everything."""
        some = any(x is not None for x in (datasets, pipelines, runs))
        want_d = [self.datasets.get(d)["id"] for d in datasets or []] if some else [d["id"] for d in self.datasets.list()]
        want_p = [self.get_pipeline(p)["id"] for p in pipelines or []] if some else [p["id"] for p in self.list_pipelines()]
        final = {r["id"] for r in self.runs.list() if r["status"] not in ("queued", "running")}
        want_r = [int(r) for r in runs or []] if some else sorted(final)
        bad = [r for r in want_r if r not in final]
        if bad:
            raise ValueError(f"Runs {bad} do not exist or are still going, so they cannot be backed up.")
        folders = [self.ws.dataset_dir(d) for d in want_d] + [self._history_dir(p) for p in want_p] + [self.ws.run_dir(r) for r in want_r]
        if not some:
            folders.append(self.ws.root / "sweeps")
        name = f"msmf-backup-{next_number(self.ws.root / 'backup_counter.json'):04d}"
        contents = {"datasets": want_d, "pipelines": want_p, "runs": want_r}

        def work(ctx):
            files = [self._pipeline_path(p) for p in want_p]
            for d in folders:
                files += [p for p in sorted(d.rglob("*")) if p.is_file() and p.suffix not in NOT_SHARED | {".tmp"} and p.name != "STOP"]
            meta = {"format": 1, "app": "msmf", "created": now_iso(), "root": str(self.ws.root), "contents": contents,
                    "releases": [r for r in self._releases() if r["run_id"] in want_r]}
            tmp = self._backups / f"{name}.tmp"
            try:
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                    z.writestr("msmf-backup.json", json.dumps(meta))
                    for i, p in enumerate(files):
                        if i % 20 == 0:
                            ctx.progress(i, len(files), f"{i:,} of {len(files):,} files")
                        if p.exists():
                            z.write(p, p.relative_to(self.ws.root).as_posix())
                tmp.replace(self._backups / f"{name}.zip")
            finally:
                tmp.unlink(missing_ok=True)
            write_json(self._backups / f"{name}.json", {"created": meta["created"], "contents": contents})
            size = (self._backups / f"{name}.zip").stat().st_size
            self._log("backed up", "backup", f"{name}.zip", f"Backed up {len(want_d)} datasets, {len(want_p)} pipelines and {len(want_r)} runs")
            return {"backup": f"{name}.zip", "bytes": size, "files": len(files), "contents": contents}

        job = self.jobs.submit("backup", {"name": name}, work, title=f"Back up to {name}.zip")
        return self._job_brief(job, "Poll msmf_get_job. A person downloads the zip on the canvas; msmf_restore_backup brings it back.")

    def upload_backup(self, filename: str, stream) -> dict:
        dest = self._backups / f"{slugify(Path(filename).stem, 'backup')}-{next_number(self.ws.root / 'backup_counter.json')}.zip"
        with open(dest, "wb") as f:
            shutil.copyfileobj(stream, f, 1 << 20)
        try:
            with zipfile.ZipFile(dest) as z:
                meta = json.loads(z.read("msmf-backup.json"))
                contents = {k: list(meta["contents"][k]) for k in ("datasets", "pipelines", "runs")}
        except (zipfile.BadZipFile, KeyError, TypeError, json.JSONDecodeError):
            dest.unlink(missing_ok=True)
            raise ValueError(f"{filename} is not an MSMF backup.") from None
        write_json(dest.with_suffix(".json"), {"created": meta.get("created"), "contents": contents})
        self._log("uploaded", "backup", dest.name, f"Uploaded backup {dest.name}")
        return {"backup": dest.name, "contents": contents, "next": "msmf_restore_backup adds its contents to this workspace."}

    def restore_backup(self, name: str) -> dict:
        """Add a backup's contents to this workspace. Nothing here is overwritten; runs that clash get new numbers."""
        path = self.backup_file(name)

        def work(ctx):
            return self._restore(path, ctx)

        job = self.jobs.submit("restore", {"name": path.name}, work, title=f"Restore {path.name}")
        return self._job_brief(job, "Poll msmf_get_job. The result says what was added, renumbered or skipped.")

    def _restore(self, path: Path, ctx) -> dict:
        from .data.download import max_bytes

        stage = self.ws.uploads / f"restore-{next_number(self.ws.root / 'backup_counter.json')}"
        out: dict[str, Any] = {"datasets": [], "pipelines": [], "runs": {}, "releases": 0, "skipped": []}
        try:
            with zipfile.ZipFile(path) as z:
                meta = json.loads(z.read("msmf-backup.json"))
                infos = [i for i in z.infolist() if not i.is_dir() and i.filename != "msmf-backup.json"]
                if sum(i.file_size for i in infos) > 20 * max_bytes() or sum(i.file_size for i in infos) > shutil.disk_usage(self.ws.root).free:
                    raise ValueError("The backup unpacks to more than this workspace has room for.")
                for n, i in enumerate(infos):
                    if n % 20 == 0:
                        ctx.progress(n, len(infos), "Unpacking")
                    rel = PurePosixPath(i.filename)
                    if (rel.is_absolute() or ".." in rel.parts or "\\" in i.filename or rel.parts[0] not in BACKUP_PARTS
                            or rel.suffix in NOT_SHARED or (i.external_attr >> 16) & 0o170000 == 0o120000):
                        raise ValueError(f"The backup contains a file it should not: {i.filename}")
                    dest = stage / Path(*rel.parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    left = i.file_size
                    with z.open(i) as src, open(dest, "wb") as f:
                        while chunk := src.read(1 << 20):
                            left -= len(chunk)
                            if left < 0:
                                raise ValueError(f"{i.filename} is larger than the backup says.")
                            f.write(chunk)
            old_root = str(meta.get("root") or self.ws.root)
            self._restore_datasets(stage, old_root, out)
            pid_map = self._restore_pipelines(stage, out)
            self._restore_runs(stage, pid_map, out)
            self._restore_releases(meta.get("releases") or [], out)
            if (stage / "sweeps").is_dir():
                for d in (stage / "sweeps").iterdir():
                    if not (self.ws.root / "sweeps" / d.name).exists():
                        shutil.copytree(d, self.ws.root / "sweeps" / d.name)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        self._target_profile.cache_clear()
        self._log("restored", "backup", path.name, f"Restored {len(out['datasets'])} datasets, {len(out['pipelines'])} pipelines, {len(out['runs'])} runs")
        return out

    def _restore_datasets(self, stage: Path, old_root: str, out: dict) -> None:
        for d in sorted((stage / "datasets").glob("*")):
            m = read_json(d / "manifest.json")
            if not m or m.get("id") != d.name:
                raise ValueError(f"The dataset {d.name} in the backup is damaged.")
            dest = self.ws.dataset_dir(d.name)
            if dest.exists():
                same = (read_json(dest / "manifest.json") or {}).get("fingerprint") == m.get("fingerprint")
                out["skipped"].append(f"dataset {d.name}: " + ("already here" if same else "a different dataset has this id here"))
                continue
            if old_root != str(self.ws.root):  # image columns hold paths inside the old workspace
                for p in (d / "cache").glob("*.parquet"):
                    df = pd.read_parquet(p)
                    for c in [c for c in df.columns if holds_text(df[c])]:
                        df[c] = df[c].map(lambda v: str(self.ws.root) + v[len(old_root):] if isinstance(v, str) and v.startswith(old_root + "/") else v)
                    df.to_parquet(p, index=False)
            shutil.move(str(d), str(dest))
            out["datasets"].append(d.name)

    def _restore_pipelines(self, stage: Path, out: dict) -> dict[str, str]:
        ids: dict[str, str] = {}
        for p in sorted((stage / "pipelines").glob("*.json")):
            doc = read_json(p)
            old = p.stem
            cur = read_json(self._pipeline_path(old))
            if cur and cur.get("config") == doc.get("config"):
                ids[old] = old
                out["skipped"].append(f"pipeline {old}: already here")
                continue
            if cur or self._history_dir(old).exists():
                new = self.save_pipeline_doc(doc["name"], doc["config"], doc.get("layout"), note="Restored from a backup")
                ids[old] = new["id"]
            else:
                write_json(self._pipeline_path(old), {**doc, "id": slugify(old)})
                if (stage / "history" / old).is_dir():
                    shutil.copytree(stage / "history" / old, self._history_dir(old))
                ids[old] = old
            out["pipelines"].append(ids[old])
        return ids

    def _restore_runs(self, stage: Path, pid_map: dict[str, str], out: dict) -> None:
        for d in sorted((stage / "runs").glob("*")):
            r = read_json(d / "run.json")
            if not r or not d.name.isdigit() or r.get("status") in ("queued", "running"):
                raise ValueError(f"The run {d.name} in the backup is damaged.")
            old = int(r["id"])
            here = self.runs.get(old)
            if here and here.get("created") == r.get("created") and here.get("config") == r.get("config"):
                out["skipped"].append(f"run {old}: already here")
                out["runs"][str(old)] = old
                continue
            new = next_number(self.ws.root / "run_counter.json")
            r.update(id=new, number=new, workspace=str(self.ws.root), restored_from=old, pipeline_id=pid_map.get(r.get("pipeline_id"), r.get("pipeline_id")))
            write_json(d / "run.json", r)
            shutil.move(str(d), str(self.ws.run_dir(new)))
            out["runs"][str(old)] = new

    def _restore_releases(self, rows: list[dict], out: dict) -> None:
        with locked(self.ws.locks / "releases.lock"):
            have = self._releases()
            taken = {r["model"] for r in have}
            add = [{**r, "run_id": out["runs"][str(r["run_id"])]} for r in rows if r["model"] not in taken and str(r["run_id"]) in out["runs"]]
            out["skipped"] += sorted({f"releases of {r['model']}: this workspace has its own" for r in rows if r["model"] in taken})
            if add:
                write_json(self._releases_file, {"releases": have + add})
            out["releases"] = len(add)


