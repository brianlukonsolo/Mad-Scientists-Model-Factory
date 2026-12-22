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
from ..service import Factory
from ..store import ACTOR, explain
from ..train.queue import FINAL
from ..workbench import PipelineConflict

WEB_DIST = Path(os.environ.get("MSMF_WEB_DIST", Path(__file__).resolve().parents[2] / "web" / "dist"))


class LinkBody(BaseModel):
    path: str
    name: str | None = None
    description: str = ""
    license: str | None = None


class ChecksBody(BaseModel):
    fields: dict
    split: dict = {}


class RowsBody(BaseModel):
    split: str
    rows: list[dict]
    replace: bool = False


class FinalizeBody(BaseModel):
    name: str | None = None
    description: str = ""
    license: str | None = None
    synthetic: bool = False


class CorrectBody(BaseModel):
    changes: list[dict]
    target: str | None = None
    name: str | None = None
    description: str = ""


class DecideBody(BaseModel):
    approve: bool


class RestoreBody(BaseModel):
    revision: int | None = None


class ApplyBody(BaseModel):
    pipeline_id: str | None = None
    name: str | None = None


class ResumeBody(BaseModel):
    epochs: int | None = None


class NotesBody(BaseModel):
    notes: str | None = None
    starred: bool | None = None


class RepeatBody(BaseModel):
    seeds: int = 3
    folds: int = 0


class BatchBody(BaseModel):
    dataset_id: str | None = None
    split: str | None = None
    path: str | None = None
    format: str = "csv"
    threshold: float | None = None


class ReleaseBody(BaseModel):
    run_id: int
    stage: str = "candidate"
    notes: str = ""
    force: bool = False


class RollbackBody(BaseModel):
    notes: str = ""


class BackupBody(BaseModel):
    datasets: list[str] | None = None
    pipelines: list[str] | None = None
    runs: list[int] | None = None


class PipelineBody(BaseModel):
    name: str | None = None
    config: dict | None = None
    layout: dict | None = None
    revision: int | None = None  # the revision this edit started from
    note: str = ""


class RunBody(BaseModel):
    pipeline_id: str | None = None
    config: dict


class SpeechBody(BaseModel):
    text: str
    voice: str | None = None
    speed: float = 1.0


class SettingsBody(BaseModel):
    allowed_roots: list[str]


class AgentsBody(BaseModel):
    restricted: bool


class PluginBody(BaseModel):
    code: str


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
    threshold: float | None = None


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


class ActorTag:
    """Everything that reaches the REST API is a person at the canvas; /mcp tags its own calls as an agent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            ACTOR.set("person")
        await self.app(scope, receive, send)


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
    from ..mcp_server import build_mcp, mcp_token, transport_security

    f = factory or Factory(settings)
    mcp = build_mcp(f)
    mcp_app = mcp.streamable_http_app(stateless_http=True, transport_security=transport_security(), host="0.0.0.0")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp.session_manager.run():
            yield
        f.close()

    app = FastAPI(title=APP_NAME, version=__version__, lifespan=lifespan)
    app.state.factory = f
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                       allow_methods=["*"], allow_headers=["*"])

    app.add_middleware(ActorTag)

    @app.exception_handler(PipelineConflict)
    async def conflict(_, exc: PipelineConflict):
        return JSONResponse({"detail": str(exc), "current": exc.current}, status_code=409)

    @app.exception_handler(ValueError)
    async def value_error(_, exc: ValueError):
        return JSONResponse({"detail": str(exc).strip("'\"")}, status_code=400)

    @app.exception_handler(ValidationError)
    async def validation_error(_, exc: ValidationError):
        return JSONResponse({"detail": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())}, status_code=422)

    @app.exception_handler(Exception)  # anything nobody expected: the server logs it, stays up and says what it can
    async def surprise(_, exc: Exception):
        return JSONResponse({"detail": explain(exc)}, status_code=500)

    # MCP endpoint (Streamable HTTP), registered before the front end's catch-all route.
    for r in mcp_app.routes:
        if isinstance(r, Route):
            app.router.routes.append(Route(r.path, endpoint=BearerGuard(r.app, mcp_token()), methods=None, name="mcp"))

    # ---------- system and settings ----------
    @app.get("/api/system")
    def system():
        return f.status()

    @app.get("/api/changes")
    def changes():
        return f.changes()

    @app.get("/api/activity")
    def activity(limit: int = 50, by: str | None = None, kind: str | None = None, id: str | None = None):
        return f.activity(limit, by, kind, id)

    @app.get("/api/settings")
    def get_settings():
        settings.refresh()
        return {"workspace": str(settings.workspace), "allowed_roots": settings.allowed_roots}

    @app.put("/api/settings")
    def put_settings(body: SettingsBody):
        return f.set_allowed_roots(body.allowed_roots)

    @app.put("/api/settings/agents")
    def restrict_agents(body: AgentsBody):
        return f.restrict_agents(body.restricted)

    @app.get("/api/plugins/{name}")
    def get_plugin(name: str):
        return f.get_plugin(name)

    @app.put("/api/plugins/{name}")
    def save_plugin(name: str, body: PluginBody):
        return f.save_plugin(name, body.code)

    @app.delete("/api/plugins/{name}")
    def delete_plugin(name: str):
        return f.delete_plugin(name)

    @app.get("/api/folders")
    def folder_requests(status: str | None = None):
        return f.folder_requests(status)

    @app.post("/api/folders/{request_id}")
    def decide_folder(request_id: int, body: DecideBody):
        return f.decide_folder(request_id, body.approve)

    @app.get("/api/backups")
    def backups():
        return f.list_backups()

    @app.post("/api/backups")
    def backup(body: BackupBody):
        return f.backup_workspace(body.datasets, body.pipelines, body.runs)

    @app.post("/api/backups/upload")
    def upload_backup(file: UploadFile = File(...)):
        return f.upload_backup(file.filename or "backup.zip", file.file)

    @app.get("/api/backups/{name}")
    def backup_file(name: str):
        p = f.backup_file(name)
        return FileResponse(p, filename=p.name)

    @app.post("/api/backups/{name}/restore")
    def restore_backup(name: str):
        return f.restore_backup(name)

    @app.delete("/api/backups/{name}")
    def delete_backup(name: str):
        return f.delete("backup", name)

    @app.get("/api/guide", response_class=PlainTextResponse)
    def guide(topic: str | None = None):
        return f.guide(topic)

    @app.get("/api/course")
    def course():
        return f.course()

    @app.get("/api/course/{lesson}")
    def course_lesson(lesson: str):
        return f.course(lesson)

    @app.post("/api/course/practice")
    def practice(lesson: str | None = None, step: int = 0):
        return f.start_practice(lesson, step)

    @app.get("/api/speech/voices")
    def voices():
        return f.voices()

    @app.post("/api/speech", response_class=FileResponse)
    def speech(body: SpeechBody):
        return FileResponse(f.speech(body.text, body.voice, body.speed), media_type="audio/wav")

    @app.get("/api/fs/browse")
    def browse(path: str | None = None):
        return f.browse(path)

    # ---------- datasets ----------
    @app.get("/api/datasets")
    def list_datasets():
        return f.list_datasets()

    @app.post("/api/datasets/link")
    def link_dataset(body: LinkBody):
        return f.datasets.get(f.link_dataset(body.path, body.name, body.description, body.license)["id"])

    @app.post("/api/datasets/upload")
    def upload_dataset(files: list[UploadFile] = File(...), name: str | None = Form(None), description: str = Form(""),
                       license: str | None = Form(None)):
        return f.upload_dataset(((x.filename or "upload.csv", x.file) for x in files), name, description, license)

    @app.get("/api/drafts")
    def drafts():
        return f.list_drafts()

    @app.post("/api/drafts/{draft}")
    def write_rows(draft: str, body: RowsBody):
        return f.write_rows(draft, body.split, body.rows, body.replace)

    @app.post("/api/drafts/{draft}/finalize")
    def finalize(draft: str, body: FinalizeBody):
        return f.datasets.get(f.finalize_dataset(draft, body.name, body.description, body.license, body.synthetic)["id"])

    @app.delete("/api/drafts/{draft}")
    def delete_draft(draft: str):
        return f.delete("draft", draft)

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
    def preview(dataset_id: str, split: str | None = None, offset: int = 0, limit: int = 50):
        return f.preview_rows(dataset_id, split, offset, limit)

    @app.post("/api/datasets/{dataset_id}/correct")
    def correct(dataset_id: str, body: CorrectBody):
        return f.correct_dataset(dataset_id, body.changes, body.target, body.name, body.description)

    @app.get("/api/datasets/{dataset_id}/card", response_class=PlainTextResponse)
    def ds_card(dataset_id: str, target: str | None = None):
        return f.dataset_card(dataset_id, target)

    @app.get("/api/datasets/{dataset_id}/target")
    def target(dataset_id: str, column: str, task: str = "auto"):
        return f.target_profile(dataset_id, column, task)

    @app.post("/api/datasets/{dataset_id}/checks")
    def checks(dataset_id: str, body: ChecksBody):
        x = body.fields
        return f.check_dataset(dataset_id, x.get("inputs"), x.get("target"), body.split, x.get("group"), x.get("task") or "auto")["checks"]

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
        return f.update_pipeline(pid, config=body.config, name=body.name, layout=body.layout, revision=body.revision,
                                 autosave=not body.note, note=body.note)

    @app.get("/api/pipelines/{pid}/history")
    def pipeline_history(pid: str, limit: int = 30):
        return f.pipeline_history(pid, limit)

    @app.post("/api/pipelines/{pid}/restore")
    def restore_pipeline(pid: str, body: RestoreBody):
        return f.restore_pipeline(pid, body.revision)

    @app.get("/api/deleted-pipelines")
    def deleted_pipelines():
        return f.deleted_pipelines()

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

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: int, body: ResumeBody):
        f.resume_run(run_id, body.epochs)
        return f.get_run_full(run_id)

    @app.post("/api/runs/{run_id}/apply")
    def apply_run(run_id: int, body: ApplyBody):
        return f.apply_run(run_id, body.pipeline_id, body.name)

    @app.put("/api/runs/{run_id}/notes")
    def annotate_run(run_id: int, body: NotesBody):
        return f.annotate_run(run_id, body.notes, body.starred)

    @app.get("/api/logs/{kind}/{id}")
    def get_log(kind: str, id: str, lines: int = 200, contains: str | None = None):
        return f.get_log(kind, id, lines, contains)

    @app.get("/api/runs/{run_id}/list")
    def run_files(run_id: int):
        return f.run_files(run_id)

    @app.get("/api/runs/{run_id}/download/{name:path}")
    def run_file(run_id: int, name: str):
        p = f.run_file(run_id, name)
        return FileResponse(p, filename=p.name)

    @app.post("/api/runs/{run_id}/predict-dataset")
    def predict_dataset(run_id: int, body: BatchBody):
        return f.predict_dataset(run_id, body.dataset_id, body.split, body.path, body.format, body.threshold)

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
                   min_confidence: float | None = None, max_confidence: float | None = None, contains: str | None = None,
                   slice: str | None = None, offset: int = 0, limit: int = 50):
        return f.get_errors(run_id, set, true_label, pred_label, only_wrong, min_confidence, max_confidence, contains, slice,
                            "confidence", offset, limit)

    @app.get("/api/compare")
    def compare(a: int, b: int, set: str = "test"):
        return f.compare_runs(a, b, set)

    @app.post("/api/runs/{run_id}/predict")
    def predict(run_id: int, body: PredictBody):
        return f.predict(run_id, body.inputs, body.top_k, body.threshold)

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

    @app.get("/api/pipelines/{pid}/sweep-space")
    def sweep_space(pid: str):
        return f.sweep_space(pid)

    @app.post("/api/pipelines/{pid}/repeat")
    def repeat(pid: str, body: RepeatBody):
        return f.repeat_training(pid, body.seeds, body.folds)

    # ---------- releases ----------
    @app.get("/api/releases")
    def releases(model: str | None = None):
        return f.list_releases(model)

    @app.post("/api/releases/{model}")
    def release(model: str, body: ReleaseBody):
        return f.release_model(model, body.run_id, body.stage, body.notes, body.force)

    @app.post("/api/releases/{model}/rollback")
    def rollback(model: str, body: RollbackBody):
        return f.rollback_model(model, body.notes)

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
