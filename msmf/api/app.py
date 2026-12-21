"""HTTP and WebSocket API, the MCP endpoint (/mcp), and the built front end. All logic lives in service.Factory."""

from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
from starlette.routing import Route

from .. import APP_NAME, __version__
from ..config import Settings
from ..data.datasets import resolve_allowed
from ..data.io import is_supported
from ..service import Factory
from ..train.queue import FINAL

WEB_DIST = Path(os.environ.get("MSMF_WEB_DIST", Path(__file__).resolve().parents[2] / "web" / "dist"))


class LinkBody(BaseModel):
    path: str
    name: str | None = None
    description: str = ""
    license: str | None = None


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


class GenerateBody(BaseModel):
    kind: str
    spec: dict
    name: str | None = None
    description: str = ""
    license: str | None = None
    dry_run: bool = False


class DownloadBody(BaseModel):
    source: str
    ref: str
    name: str | None = None
    config: str | None = None
    splits: list[str] | None = None
    max_rows: int | None = None
    sha256: str | None = None
    description: str = ""
    dry_run: bool = False


class PredictBody(BaseModel):
    inputs: list[Any]
    top_k: int = 3


class ExportBody(BaseModel):
    formats: list[str] | None = None


class CardBody(BaseModel):
    fields: dict


class EvaluateBody(BaseModel):
    dataset_id: str
    split: str | None = None


class SweepBody(BaseModel):
    trials: int = 10
    space: dict | None = None
    max_minutes_per_trial: float | None = None


class BearerGuard:
    """Optional bearer token for /mcp (MSMF_MCP_TOKEN). The web app itself is bound to 127.0.0.1."""

    def __init__(self, app, token: str | None):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if self.token and scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            got = headers.get(b"authorization", b"").decode()
            if not hmac.compare_digest(got, f"Bearer {self.token}"):
                res = JSONResponse({"error": "MSMF_MCP_TOKEN is set; send Authorization: Bearer <token>."}, status_code=401)
                await res(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(settings: Settings, factory: Factory | None = None) -> FastAPI:
    from mcp.server.transport_security import TransportSecuritySettings

    from ..mcp_server import build_mcp, mcp_token

    f = factory or Factory(settings)
    mcp = build_mcp(f)
    hosts = [h.strip() for h in os.environ.get("MSMF_MCP_ALLOWED_HOSTS", "localhost:*,127.0.0.1:*,host.docker.internal:*,msmf:*,[::1]:*").split(",")
             if h.strip()]
    security = TransportSecuritySettings(enable_dns_rebinding_protection=hosts != ["*"], allowed_hosts=hosts,
                                         allowed_origins=["http://localhost:*", "http://127.0.0.1:*"])
    mcp_app = mcp.streamable_http_app(stateless_http=True, transport_security=security, host="0.0.0.0")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp.session_manager.run():
            yield
        f.close()

    app = FastAPI(title=APP_NAME, version=__version__, lifespan=lifespan)
    app.state.factory = f
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ValueError)
    async def value_error(_, exc: ValueError):
        return JSONResponse({"detail": str(exc).strip("'\"")}, status_code=400)

    @app.exception_handler(ValidationError)
    async def validation_error(_, exc: ValidationError):
        return JSONResponse({"detail": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())}, status_code=422)

    # MCP endpoint (Streamable HTTP), registered before the front end's catch-all route.
    for r in mcp_app.routes:
        if isinstance(r, Route):
            app.router.routes.append(Route(r.path, endpoint=BearerGuard(r.app, mcp_token()), methods=None, name="mcp"))

    # ---------- system and settings ----------
    @app.get("/api/system")
    def system():
        return f.status()

    @app.get("/api/settings")
    def get_settings():
        return {"workspace": str(settings.workspace), "allowed_roots": settings.allowed_roots}

    @app.put("/api/settings")
    def put_settings(body: SettingsBody):
        return f.set_allowed_roots(body.allowed_roots)

    @app.get("/api/guide", response_class=PlainTextResponse)
    def guide(topic: str | None = None):
        return f.guide(topic)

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
        except ValueError:
            pass
        return {"path": str(p), "parent": parent, "entries": entries[:500], "data_files": sum(1 for e in entries if e["kind"] == "file")}

    # ---------- datasets ----------
    @app.get("/api/datasets")
    def list_datasets():
        return f.list_datasets()

    @app.post("/api/datasets/link")
    def link_dataset(body: LinkBody):
        return f.datasets.link(body.path, body.name, body.description, body.license)

    @app.post("/api/datasets/upload")
    def upload_dataset(files: list[UploadFile] = File(...), name: str | None = Form(None)):
        return f.datasets.upload(((x.filename or "upload.csv", x.file) for x in files), name)

    @app.post("/api/datasets/generate")
    def generate(body: GenerateBody):
        return f.generate_dataset(body.kind, body.spec, body.name, body.description, body.license, body.dry_run)

    @app.get("/api/datasets/search")
    def search(query: str, source: str = "huggingface", limit: int = 10, task: str | None = None):
        return f.search_datasets(query, source, limit, task)

    @app.post("/api/datasets/download")
    def download(body: DownloadBody):
        return f.download_dataset(body.source, body.ref, body.name, body.config, body.splits, body.max_rows, body.sha256,
                                  body.description, body.dry_run)

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str):
        return f.datasets.get(dataset_id)

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        return f.delete_dataset(dataset_id)

    @app.get("/api/datasets/{dataset_id}/preview")
    def preview(dataset_id: str, split: str | None = None):
        return f.datasets.preview(dataset_id, split)

    @app.get("/api/datasets/{dataset_id}/card", response_class=PlainTextResponse)
    def ds_card(dataset_id: str, target: str | None = None):
        return f.dataset_card(dataset_id, target)

    @app.get("/api/datasets/{dataset_id}/target")
    def target(dataset_id: str, column: str):
        return f.target_profile(dataset_id, column)

    @app.post("/api/datasets/{dataset_id}/checks")
    def checks(dataset_id: str, body: ChecksBody):
        return f.datasets.checks(dataset_id, body.fields, body.split)

    # ---------- pipelines ----------
    @app.get("/api/pipelines")
    def list_pipelines():
        out = f.list_pipelines()
        if not out:
            out = [f.save_pipeline_doc("First pipeline", {"name": "First pipeline"})]
        return out

    @app.post("/api/pipelines")
    def new_pipeline(body: PipelineBody):
        name = body.name or "Untitled pipeline"
        return f.save_pipeline_doc(name, body.config or {"name": name}, body.layout)

    @app.get("/api/pipelines/{pid}")
    def get_pipeline(pid: str):
        try:
            return f.get_pipeline(pid)
        except ValueError as e:
            raise HTTPException(404, str(e))

    @app.put("/api/pipelines/{pid}")
    def save_pipeline(pid: str, body: PipelineBody):
        return f.update_pipeline(pid, config=body.config if body.config is not None else f.get_pipeline(pid)["config"],
                                 layout=body.layout)

    @app.delete("/api/pipelines/{pid}")
    def delete_pipeline(pid: str):
        return f.delete_pipeline(pid)

    @app.get("/api/model-types")
    def model_types():
        return f.model_types()

    @app.post("/api/estimate")
    def post_estimate(body: dict):
        return f.estimate(body)

    @app.post("/api/dryrun")
    def dryrun(body: dict):
        return f.dryrun(body, timeout=300)

    # ---------- runs ----------
    @app.get("/api/runs")
    def list_runs():
        return f.runs.list()

    @app.post("/api/runs")
    def create_run(body: RunBody):
        if not body.config.get("dataset_id"):
            raise HTTPException(400, "Choose a dataset in the Data block first.")
        fields = body.config.get("fields") or {}
        if not fields.get("target") or not fields.get("inputs"):
            raise HTTPException(400, "Choose the input columns and the column to predict in the Field map block.")
        res = f.train(body.pipeline_id, body.config)
        return f.get_run_full(res["id"])

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: int):
        try:
            return f.get_run_full(run_id)
        except ValueError as e:
            raise HTTPException(404, str(e))

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: int):
        return f.delete_run(run_id)

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: int):
        f.stop_run(run_id)
        return f.get_run_full(run_id)

    @app.get("/api/runs/{run_id}/events")
    def events(run_id: int, since: int = 0):
        r = f.get_run_full(run_id)
        ev = f.read_events(run_id, since)
        return {"events": ev, "next": since + len(ev), "status": r["status"]}

    @app.get("/api/runs/{run_id}/eval")
    def run_eval(run_id: int):
        return f.evaluation_raw(run_id)

    @app.get("/api/runs/{run_id}/errors")
    def run_errors(run_id: int, set: str = "test", true_label: str | None = None, pred_label: str | None = None, only_wrong: bool = True,
                   contains: str | None = None, offset: int = 0, limit: int = 50):
        return f.get_errors(run_id, set, true_label, pred_label, only_wrong, None, None, contains, None, "confidence", offset, limit)

    @app.get("/api/compare")
    def compare(a: int, b: int, set: str = "test"):
        return f.compare_runs(a, b, set)

    @app.post("/api/runs/{run_id}/predict")
    def predict(run_id: int, body: PredictBody):
        return f.predict(run_id, body.inputs, body.top_k)

    @app.post("/api/runs/{run_id}/export")
    def export(run_id: int, body: ExportBody):
        return f.export(run_id, body.formats)

    @app.get("/api/runs/{run_id}/exports")
    def exports(run_id: int):
        return f.exports(run_id)

    @app.get("/api/runs/{run_id}/files/{name:path}")
    def export_file(run_id: int, name: str):
        p = f.export_file(run_id, name)
        return FileResponse(p, filename=p.name)

    @app.post("/api/runs/{run_id}/evaluate")
    def evaluate_other(run_id: int, body: EvaluateBody):
        return f.evaluate_run(run_id, body.dataset_id, body.split)

    @app.get("/api/runs/{run_id}/card", response_class=PlainTextResponse)
    def card(run_id: int):
        return f.model_card(run_id)

    @app.put("/api/runs/{run_id}/card")
    def put_card(run_id: int, body: CardBody):
        return f.update_model_card(run_id, body.fields)

    @app.post("/api/pipelines/{pid}/sweep")
    def sweep(pid: str, body: SweepBody):
        return f.start_sweep(pid, body.trials, body.space, body.max_minutes_per_trial)

    # ---------- jobs ----------
    @app.get("/api/jobs")
    def jobs(limit: int = 30, kind: str | None = None):
        return f.list_jobs(limit, kind)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str, wait: float = 0):
        return f.get_job(job_id, wait)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return f.cancel_job(job_id)

    @app.websocket("/ws/runs/{run_id}")
    async def run_socket(sock: WebSocket, run_id: int, since: int = 0):
        await sock.accept()
        pos = since
        try:
            while True:
                ev = f.read_events(run_id, pos)
                if ev:
                    pos += len(ev)
                    await sock.send_json({"events": ev, "next": pos})
                r = f.runs.get(run_id) or {}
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
            if path.startswith(("api/", "ws/", "mcp")):
                raise HTTPException(404)
            file = WEB_DIST / path
            if path and file.is_file():
                return FileResponse(file)
            return FileResponse(WEB_DIST / "index.html")

    return app
