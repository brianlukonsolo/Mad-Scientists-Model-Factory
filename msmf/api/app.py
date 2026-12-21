"""HTTP and WebSocket API, plus the built front end."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .. import APP_NAME, APP_SHORT, __version__
from ..config import Settings
from ..data.datasets import DataError, DatasetStore, infer_task, resolve_allowed
from ..data.io import is_supported
from ..models.builder import estimate
from ..models.spec import PipelineConfig
from ..store import Workspace, now_iso, read_json, slugify, write_json
from ..system import gpu_info, versions
from ..train.queue import FINAL, RunManager

WEB_DIST = Path(os.environ.get("MSMF_WEB_DIST", Path(__file__).resolve().parents[2] / "web" / "dist"))


class LinkBody(BaseModel):
    path: str
    name: str | None = None


class ChecksBody(BaseModel):
    fields: dict
    split: dict = {}


class PipelineBody(BaseModel):
    name: str | None = None
    config: dict | None = None
    layout: dict | None = None


class RunBody(BaseModel):
    pipeline_id: str | None = None
    config: dict


class SettingsBody(BaseModel):
    allowed_roots: list[str]


def create_app(settings: Settings) -> FastAPI:
    ws = Workspace(settings.workspace)
    datasets = DatasetStore(ws, settings)
    runs = RunManager(ws)
    app = FastAPI(title=APP_NAME, version=__version__)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(DataError)
    async def data_error(_, exc: DataError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ValidationError)
    async def validation_error(_, exc: ValidationError):
        return JSONResponse({"detail": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())}, status_code=422)

    # ---------- system and settings ----------
    @app.get("/api/system")
    def system():
        return {"app": APP_NAME, "short": APP_SHORT, "version": __version__, "gpu": gpu_info(), "versions": versions(),
                "workspace": str(settings.workspace), "workspace_synced": settings.is_synced_folder(), "queue": runs.status(),
                "allowed_roots": settings.allowed_roots, "in_docker": Path("/.dockerenv").exists()}

    @app.get("/api/settings")
    def get_settings():
        return {"workspace": str(settings.workspace), "allowed_roots": settings.allowed_roots}

    @app.put("/api/settings")
    def put_settings(body: SettingsBody):
        roots = []
        for r in body.allowed_roots:
            p = Path(r).expanduser()
            if not p.is_dir():
                raise HTTPException(400, f"{r} is not a folder.")
            roots.append(str(p.resolve()))
        settings.allowed_roots = roots
        settings.save()
        return get_settings()

    @app.get("/api/fs/browse")
    def browse(path: str | None = None):
        if not path:
            return {"path": None, "parent": None, "entries": [{"name": r, "path": r, "kind": "folder"} for r in settings.allowed_roots]}
        p = resolve_allowed(path, settings)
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
            raise HTTPException(403, f"No permission to read {p}.")
        parent = None
        try:
            resolve_allowed(str(p.parent), settings)
            parent = str(p.parent) if p.parent != p else None
        except DataError:
            pass
        return {"path": str(p), "parent": parent, "entries": entries[:500],
                "data_files": sum(1 for e in entries if e["kind"] == "file")}

    # ---------- datasets ----------
    @app.get("/api/datasets")
    def list_datasets():
        return datasets.list()

    @app.post("/api/datasets/link")
    def link_dataset(body: LinkBody):
        return datasets.link(body.path, body.name)

    @app.post("/api/datasets/upload")
    def upload_dataset(files: list[UploadFile] = File(...), name: str | None = Form(None)):
        return datasets.upload(((f.filename or "upload.csv", f.file) for f in files), name)

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str):
        return datasets.get(dataset_id)

    @app.get("/api/datasets/{dataset_id}/preview")
    def preview(dataset_id: str, split: str | None = None):
        return datasets.preview(dataset_id, split)

    @lru_cache(maxsize=64)
    def target_profile(dataset_id: str, column: str) -> str:
        return json.dumps(datasets.target_profile(dataset_id, column))

    @app.get("/api/datasets/{dataset_id}/target")
    def target(dataset_id: str, column: str):
        return json.loads(target_profile(dataset_id, column))

    @app.post("/api/datasets/{dataset_id}/checks")
    def checks(dataset_id: str, body: ChecksBody):
        return datasets.checks(dataset_id, body.fields, body.split)

    # ---------- pipelines ----------
    def pipeline_path(pid: str) -> Path:
        return ws.pipelines / f"{slugify(pid)}.json"

    @app.get("/api/pipelines")
    def list_pipelines():
        out = [read_json(p) for p in sorted(ws.pipelines.glob("*.json"))]
        out = [p for p in out if p]
        if not out:
            out = [new_pipeline(PipelineBody(name="First pipeline"))]
        return sorted(out, key=lambda p: p.get("updated", ""), reverse=True)

    @app.post("/api/pipelines")
    def new_pipeline(body: PipelineBody):
        name = body.name or "Untitled pipeline"
        pid, n = slugify(name, "pipeline"), 2
        while pipeline_path(pid).exists():
            pid, n = f"{slugify(name, 'pipeline')}-{n}", n + 1
        cfg = PipelineConfig(**(body.config or {"name": name})).model_dump()
        doc = {"id": pid, "name": name, "config": cfg, "layout": body.layout or {}, "updated": now_iso()}
        write_json(pipeline_path(pid), doc)
        return doc

    @app.get("/api/pipelines/{pid}")
    def get_pipeline(pid: str):
        doc = read_json(pipeline_path(pid))
        if not doc:
            raise HTTPException(404, "No such pipeline.")
        return doc

    @app.put("/api/pipelines/{pid}")
    def save_pipeline(pid: str, body: PipelineBody):
        doc = get_pipeline(pid)
        if body.config is not None:
            doc["config"] = PipelineConfig(**body.config).model_dump()
            doc["name"] = doc["config"]["name"]
        if body.layout is not None:
            doc["layout"] = body.layout
        doc["updated"] = now_iso()
        write_json(pipeline_path(pid), doc)
        return doc

    # ---------- model estimates ----------
    def dims(cfg: PipelineConfig) -> dict:
        if not cfg.dataset_id or not cfg.fields.target or not cfg.fields.inputs:
            return {"ready": False, "in_dim": cfg.features.max_features, "in_exact": False, "out_dim": 2, "task": "classification",
                    "train_rows": None, "split": None}
        m = datasets.get(cfg.dataset_id)
        kinds = {c["name"]: c for c in m["columns"]}
        tp = json.loads(target_profile(cfg.dataset_id, cfg.fields.target))
        task = cfg.fields.task if cfg.fields.task != "auto" else tp["task"]
        out_dim = len(tp["classes"]) if task == "classification" and "classes" in tp else 1
        in_dim, exact = 0, True
        for c in cfg.fields.inputs:
            k = kinds.get(c, {}).get("kind")
            if k in ("text", "complex"):
                exact = False
            elif k == "numeric":
                in_dim += 1
            elif k == "category":
                in_dim += min(kinds[c]["unique"], cfg.features.max_categories) + 1
        if not exact:
            in_dim += cfg.features.max_features
            # A finished run with the same data and features knows the exact width.
            for r in runs.list():
                full = runs.get(r["id"]) or {}
                rc = full.get("config", {})
                if (r.get("status") in ("done", "stopped") and full.get("summary") and rc.get("dataset_id") == cfg.dataset_id
                        and rc.get("fields", {}).get("inputs") == cfg.fields.inputs and rc.get("features") == cfg.features.model_dump()):
                    in_dim, exact = full["summary"]["in_dim"], True
                    break
        counts = datasets.split_counts(cfg.dataset_id, cfg.split.model_dump())
        return {"ready": True, "in_dim": in_dim, "in_exact": exact, "out_dim": out_dim, "task": task, "train_rows": counts["train"], "split": counts}

    @app.post("/api/estimate")
    def post_estimate(body: dict):
        cfg = PipelineConfig(**body)
        d = dims(cfg)
        est = estimate(cfg.model, d["in_dim"], d["out_dim"], cfg.train.batch_size, d["train_rows"])
        return d | est

    @app.post("/api/dryrun")
    def dryrun(body: dict):
        cfg = PipelineConfig(**body)
        d = dims(cfg)
        req = {"model": cfg.model.model_dump(), "in_dim": d["in_dim"], "out_dim": d["out_dim"], "batch": cfg.train.batch_size, "device": cfg.train.device}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.run([sys.executable, "-m", "msmf.train.dryrun"], input=json.dumps(req), capture_output=True, text=True,
                                  timeout=120, creationflags=flags)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "The dry run took longer than 2 minutes.")
        lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
        if not lines:
            raise HTTPException(500, f"The dry run failed: {proc.stderr[-600:]}")
        res = json.loads(lines[-1])
        if res.get("ok") and d.get("train_rows"):
            steps = -(-d["train_rows"] // cfg.train.batch_size)
            res["epoch_seconds"] = res["ms_per_batch"] * steps / 1000
        return res | {"in_dim": d["in_dim"], "in_exact": d["in_exact"]}

    # ---------- runs ----------
    @app.get("/api/runs")
    def list_runs():
        return runs.list()

    @app.post("/api/runs")
    def create_run(body: RunBody):
        cfg = PipelineConfig(**body.config)
        if not cfg.dataset_id:
            raise HTTPException(400, "Choose a dataset in the Data block first.")
        if not cfg.fields.target or not cfg.fields.inputs:
            raise HTTPException(400, "Choose the input columns and the column to predict in the Field map block.")
        return runs.create(cfg.model_dump(), body.pipeline_id)

    def get_run_or_404(run_id: int) -> dict:
        r = runs.get(run_id)
        if not r:
            raise HTTPException(404, f"Run {run_id} does not exist.")
        return r

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: int):
        r = get_run_or_404(run_id)
        r["queue_position"] = (list(runs.queue).index(run_id) + 1) if run_id in runs.queue else None
        return r

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: int):
        get_run_or_404(run_id)
        return runs.stop(run_id)

    def read_events(run_id: int, since: int) -> list[dict]:
        path = ws.run_dir(run_id) / "metrics.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        out = []
        for l in lines[since:]:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                break  # half-written last line; read it next time
        return out

    @app.get("/api/runs/{run_id}/events")
    def events(run_id: int, since: int = 0):
        r = get_run_or_404(run_id)
        ev = read_events(run_id, since)
        return {"events": ev, "next": since + len(ev), "status": r["status"]}

    @app.get("/api/runs/{run_id}/eval")
    def run_eval(run_id: int):
        get_run_or_404(run_id)
        d = ws.run_dir(run_id) / "eval"
        sets = {p.stem: read_json(p) for p in sorted(d.glob("*.json")) if p.stem != "latency"} if d.exists() else {}
        return {"sets": sets, "latency": read_json(d / "latency.json", {}), "training": read_json(ws.run_dir(run_id) / "training.json")}

    @app.websocket("/ws/runs/{run_id}")
    async def run_socket(sock: WebSocket, run_id: int, since: int = 0):
        await sock.accept()
        pos = since
        try:
            while True:
                ev = read_events(run_id, pos)
                if ev:
                    pos += len(ev)
                    await sock.send_json({"events": ev, "next": pos})
                r = runs.get(run_id) or {}
                if r.get("status") in FINAL and not ev:
                    await sock.send_json({"events": [], "next": pos, "final": r.get("status")})
                    break
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            return
        await sock.close()

    # ---------- front end ----------
    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith(("api/", "ws/")):
                raise HTTPException(404)
            f = WEB_DIST / path
            if path and f.is_file():
                return FileResponse(f)
            return FileResponse(WEB_DIST / "index.html")

    return app
