"""People and agents working in one workspace: revisions, history, activity, folders, files, corrections, releases, backups."""

from __future__ import annotations

import base64
import json
import zipfile

import pandas as pd
import pytest
from conftest import make_factory, wait_job
from fastapi.testclient import TestClient

from msmf import plugins
from msmf.api.app import create_app
from msmf.data.datasets import infer_task
from msmf.data.io import parse_labels
from msmf.eval.metrics import multilabel_report
from msmf.eval.quality import compare_multilabel, run_golden
from msmf.models.spec import PipelineConfig
from msmf.store import ACTOR, now_iso, write_json
from msmf.train.repeat import plan


def mcp(c: TestClient, name: str, args: dict | None = None) -> dict:
    h = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"}
    r = c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})
    body = r.text
    if "data:" in body:
        body = [line for line in body.splitlines() if line.startswith("data:")][-1][5:]
    res = json.loads(body)["result"]
    text = res["content"][0]["text"] if res["content"] else ""
    return {"error": text} if res.get("isError") else res.get("structuredContent") or json.loads(text)


def fake_run(f, run_id: int, gates_ok: bool = True) -> None:
    """A finished run without training one."""
    cfg = PipelineConfig(name=f"run {run_id}", dataset_id=f.ds, fields={"inputs": ["text"], "target": "label"}).model_dump()
    d = f.ws.run_dir(run_id)
    (d / "logs").mkdir(parents=True)
    (d / "eval").mkdir()
    (d / "checkpoints").mkdir()
    (d / "logs" / "train.log").write_text("epoch 1\nsomething odd\n", encoding="utf-8")
    (d / "checkpoints" / "best.safetensors").write_bytes(b"\x00\x01weights")
    (d / "checkpoints" / "state.pt").write_bytes(b"state")
    (d / "metrics.jsonl").touch()
    write_json(d / "run.json", {"id": run_id, "number": run_id, "name": cfg["name"], "status": "done", "created": now_iso(), "config": cfg,
                                "dataset_id": f.ds, "pipeline_id": None, "workspace": str(f.ws.root), "tags": {},
                                "summary": {"task": "classification", "family": "vector", "sets": {},
                                            "gates": {"passed": gates_ok, "results": [{"text": "macro_f1 >= 0.9", "passed": gates_ok}]}}})


# ---------------------------------------------------------------------------------------------- revisions
def test_a_stale_canvas_save_cannot_undo_an_agents_change(fx):
    c = TestClient(create_app(fx.settings, fx), raise_server_exceptions=False)
    with c:
        doc = c.post("/api/pipelines", json={"name": "Shared", "config": {"name": "Shared"}}).json()
        res = mcp(c, "msmf_update_pipeline", {"pipeline_id": doc["id"], "patch": {"train": {"lr": 0.05}}, "expected_revision": 1, "note": "faster"})
        assert res["revision"] == 2
        doc["config"]["train"]["epochs"] = 7
        r = c.put(f"/api/pipelines/{doc['id']}", json={"config": doc["config"], "revision": 1})
        assert r.status_code == 409 and r.json()["current"]["config"]["train"]["lr"] == 0.05
        assert "agent" in r.json()["detail"].lower()
        now = c.get(f"/api/pipelines/{doc['id']}").json()
        assert now["config"]["train"]["lr"] == 0.05 and now["updated_by"] == "agent"
        # Moving blocks is not a change of settings: no conflict, no new revision.
        assert c.put(f"/api/pipelines/{doc['id']}", json={"layout": {"a": 1}, "revision": 1}).json()["revision"] == 2
        stale = mcp(c, "msmf_update_pipeline", {"pipeline_id": doc["id"], "patch": {"train": {"lr": 0.1}}, "expected_revision": 1})
        assert "revision 2" in stale["error"]
        who = {(e["by"], e["action"]) for e in c.get("/api/activity").json()}
        assert ("person", "created") in who and ("agent", "changed") in who


def test_history_restores_revisions_and_deleted_pipelines(fx):
    p = fx.create_pipeline("Undo me", fx.ds, config={"train": {"lr": 0.001}})["id"]
    fx.update_pipeline(p, {"train": {"lr": 0.5}}, note="too high")
    top = fx.pipeline_history(p)[0]
    assert top["revision"] == 2 and top["changes"] == [{"path": "train.lr", "from": 0.001, "to": 0.5}] and top["note"] == "too high"
    assert fx.restore_pipeline(p, 1)["config"]["train"]["lr"] == 0.001
    assert fx.get_pipeline(p)["revision"] == 3
    fx.delete("pipeline", p)
    assert [d["id"] for d in fx.deleted_pipelines()] == [p]
    assert fx.save_pipeline_doc("Undo me", {"name": "Undo me"})["id"] != p  # the id stays reserved for undo
    assert fx.restore_pipeline(p)["config"]["dataset_id"] == fx.ds
    with pytest.raises(ValueError, match="no saved revision"):
        fx.restore_pipeline(p, 99)


def test_autosaves_are_merged_but_an_agents_revision_is_kept(fx):
    p = fx.save_pipeline_doc("Typing", {"name": "Typing"})["id"]
    token = ACTOR.set("person")
    for i in range(5):
        fx.update_pipeline(p, {"train": {"epochs": 10 + i}}, autosave=True)
    ACTOR.reset(token)
    fx.update_pipeline(p, {"train": {"epochs": 3}})
    assert [h["revision"] for h in fx.pipeline_history(p)] == [7, 6, 1]


def test_pipelines_from_older_versions_open_and_gain_history(fx):
    write_json(fx.ws.pipelines / "old.json", {"id": "old", "name": "Old", "config": {"name": "Old"}, "layout": {}, "updated": now_iso()})
    assert fx.get_pipeline("old")["revision"] == 1
    fx.update_pipeline("old", {"train": {"epochs": 3}})
    assert [h["revision"] for h in fx.pipeline_history("old")] == [2, 1]
    fx.restore_pipeline("old", 1)


def test_changes_stamp_moves_when_something_changes(fx):
    before = fx.changes()
    assert fx.changes() == before
    fx.save_pipeline_doc("New", {"name": "New"})
    after = fx.changes()
    assert after["pipelines"] != before["pipelines"] and after["datasets"] == before["datasets"]


def test_two_processes_share_one_queue_and_leave_each_others_jobs_alone(fx, tmp_path):
    assert fx.runs.is_owner
    job = fx.jobs.submit("slow", {}, lambda ctx: [__import__("time").sleep(0.05) or ctx.check() for _ in range(400)])
    other = make_factory(tmp_path / "ws", tmp_path / "data")  # as an agent platform on the same workspace would
    try:
        assert not other.runs.is_owner
        assert other.get_job(job["id"])["status"] in ("queued", "running")  # not marked interrupted
        other.cancel_job(job["id"])
        assert wait_job(fx, job["id"], 20)["status"] == "cancelled"
    finally:
        other.close()


# ---------------------------------------------------------------------------------------------- folders and files
def test_agents_open_folders_unless_a_person_restricts_them(fx, tmp_path):
    new, other = tmp_path / "more", tmp_path / "other"
    for d in (new, other):
        d.mkdir()
        (d / "a.csv").write_text("text,label\nhi,a\nyo,b\n", encoding="utf-8")
    code = "PLUGIN = {'name': 'mine', 'options': {}}\ndef build(i, o, x): pass\n"
    c = TestClient(create_app(fx.settings, fx))
    with c:
        assert mcp(c, "msmf_status")["agents_restricted"] is False
        assert "msmf_add_folder" in mcp(c, "msmf_browse_files", {"path": str(new)})["error"]
        assert mcp(c, "msmf_add_folder", {"path": str(new)})["status"] == "approved"
        assert mcp(c, "msmf_browse_files", {"path": str(new)})["data_files"] == 1
        assert str(new) not in mcp(c, "msmf_remove_folder", {"path": str(new)})["allowed_roots"]
        assert mcp(c, "msmf_save_plugin", {"name": "mine", "code": code})["error"] is None

        assert c.put("/api/settings/agents", json={"restricted": True}).json()["agents_restricted"] is True
        req = mcp(c, "msmf_add_folder", {"path": str(other), "reason": "more examples"})
        assert req["status"] == "pending" and str(other) not in fx.settings.allowed_roots
        for tool, args in (("msmf_save_plugin", {"name": "mine", "code": code}), ("msmf_remove_folder", {"path": fx.settings.allowed_roots[0]}),
                           ("msmf_delete", {"kind": "plugin", "id": "mine", "confirm": True})):
            assert "restricted" in mcp(c, tool, args)["error"]
        token = ACTOR.set("agent")
        with pytest.raises(ValueError, match="restricted"):
            fx.decide_folder(req["id"], True)
        with pytest.raises(ValueError, match="Only a person"):
            fx.restrict_agents(False)
        ACTOR.reset(token)
        assert make_factory(fx.settings.workspace).settings.agents_restricted()  # it survives a restart
        assert c.post(f"/api/folders/{req['id']}", json={"approve": True}).json()["status"] == "approved"
        assert fx.settings.agents_restricted() and mcp(c, "msmf_browse_files", {"path": str(other)})["data_files"] == 1
        c.put("/api/settings/agents", json={"restricted": False})
        assert mcp(c, "msmf_delete", {"kind": "plugin", "id": "mine", "confirm": True})["deleted"] == "mine"


def test_saving_a_plugin_parses_it_and_never_runs_it(fx, monkeypatch, tmp_path):
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "base.py").write_text("PLUGIN = {'name': 'base'}\ndef build(i, o, x): pass\n")
    monkeypatch.setenv("MSMF_PLUGINS_DIR", str(installed))
    for bad in ("x = 1", "PLUGIN = {}\n", "def build(:"):
        with pytest.raises(ValueError, match="was not saved"):
            fx.save_plugin("bad", bad)
    with pytest.raises(ValueError, match="letters or digits"):
        fx.save_plugin("../", "")
    p = fx.save_plugin("../../Base", "raise SystemExit('ran')\nPLUGIN = {'name': 'base', 'summary': 'mine'}\ndef build(i, o, x): pass\n")
    assert p["file"] == "base.py" and [q.name for q in (fx.ws.root / "plugins").iterdir()] == ["base.py"]
    assert [q["summary"] for q in fx.model_types()["plugins"]["installed"]] == ["mine"]  # the workspace's own wins
    assert "SystemExit" in fx.get_plugin("base")["code"]
    fx.delete("plugin", "base")
    with pytest.raises(ValueError, match="read only"):
        fx.delete("plugin", "base")


def test_upload_in_pieces_and_refuse_bad_files(fx):
    text = "text,label\n" + "".join(f"row {i},{'ab'[i % 2]}\n" for i in range(50))
    data = base64.b64encode(text.encode()).decode()
    cut = len(data) // 8 * 4
    fx.upload_file("../../train.csv", data[:cut], "base64", "mine", finish=False)
    res = fx.upload_file("train.csv", data[cut:], "base64", "mine", append=True, name="Mine")
    assert res["splits"] == {"train": 50} and res["id"] == "mine-v1"
    with pytest.raises(ValueError, match="not a supported"):
        fx.upload_file("model.pkl", "x")
    with pytest.raises(ValueError, match="nothing|no .* to append|There is no"):
        fx.upload_file("b.csv", "x", append=True, upload="other")


def test_run_files_are_listed_and_read_without_training_state_or_escapes(fx):
    fake_run(fx, 1)
    names = [f["name"] for f in fx.run_files(1)]
    assert "checkpoints/best.safetensors" in names and "checkpoints/state.pt" not in names
    r = fx.read_run_file(1, "checkpoints/best.safetensors")
    assert base64.b64decode(r["content"]) == b"\x00\x01weights" and r["end"] and len(r["sha256"]) == 64
    for bad in ("../2/run.json", "/etc/passwd", "checkpoints/state.pt"):
        with pytest.raises(ValueError, match="has no file"):
            fx.run_file(1, bad)
    assert fx.get_log("run", "1", contains="odd")["log"] == "something odd"


# ---------------------------------------------------------------------------------------------- data
def test_copula_dry_run_registers_nothing(fx, tmp_path):
    d = tmp_path / "data" / "nums"
    d.mkdir()
    pd.DataFrame({"a": range(60), "b": [i * 2.5 for i in range(60)], "c": ["x", "y"] * 30}).to_csv(d / "t.csv", index=False)
    src = fx.link_dataset(str(d), "nums")["id"]
    n = len(fx.list_datasets())
    j = wait_job(fx, fx.generate_dataset("copula", {"dataset_id": src}, dry_run=True)["job_id"])
    assert j["status"] == "done" and j["result"]["dry_run"] and j["result"]["rows"] and len(fx.list_datasets()) == n


def test_corrections_make_a_new_version_and_keep_the_old(fx):
    res = fx.correct_dataset(fx.ds, [{"split": "test", "row": 4, "label": "fixed"}, {"split": "train", "row": 0, "drop": True},
                                     {"split": "dev", "row": 1, "set": {"size": 3}}])
    assert res["version"] == 2 and res["rows_dropped"] == 1 and res["splits"]["train"] == 299
    assert fx.datasets.load(res["id"], "test")["label"][4] == "fixed" and fx.datasets.load(fx.ds, "test")["label"][4] != "fixed"
    assert fx.datasets.load(res["id"], "dev")["size"][1] == 3
    for bad in ([{"split": "test", "row": 9999, "label": "x"}], [{"split": "test", "row": 1}], [{"split": "dev", "row": 1, "set": {"size": "big"}}]):
        with pytest.raises(ValueError):
            fx.correct_dataset(fx.ds, bad)


def test_settings_that_do_not_exist_are_refused_with_a_hint(fx):
    with pytest.raises(ValueError, match=r"no setting template\. Did you mean model\.template"):
        fx.create_pipeline("Typo", fx.ds, config={"template": "plugin"})
    pid = fx.create_pipeline("Fine", fx.ds, config={"model": {"plugin_options": {"anything": 1}, "hidden": [{"units": 8}]}})["id"]
    with pytest.raises(ValueError, match=r"no setting train\.learning_rate"):
        fx.update_pipeline(pid, {"train": {"learning_rate": 0.1}})
    with pytest.raises(ValueError, match=r"no setting model\.hidden\.unit\. Did you mean model\.hidden\.units"):
        fx.update_pipeline(pid, {"model": {"hidden": [{"unit": 8}]}})
    assert fx.get_pipeline(pid)["revision"] == 1


def test_a_plugins_size_is_left_blank_not_guessed(fx):
    pid = fx.create_pipeline("Mine", fx.ds, template="plugin", config={"model": {"plugin": "anything"}})["id"]
    est = fx.estimate_for(pid)
    assert est["trainable"] is None and est["memory"] is None and "dry_run" in est["warnings"][0]


def test_folds_cover_every_row_once_and_leave_test_alone(fx):
    fields, seen, tests = {"inputs": ["text"], "target": "label"}, [], set()
    for k in range(4):
        fr, _ = fx.datasets.materialize(fx.ds, fields, {"folds": 4, "fold": k}, "classification")
        seen += fr["dev"]["text"].tolist()
        tests.add(tuple(fr["test"]["text"]))
        assert not set(fr["dev"]["text"]) & set(fr["train"]["text"])
    assert len(seen) == len(set(seen)) == 360 and len(tests) == 1
    todo = plan(PipelineConfig(name="p").model_dump(), seeds=2, folds=3)
    assert len(todo) == 6 and {t["config"]["split"]["fold"] for t in todo} == {0, 1, 2} and len({t["config"]["train"]["seed"] for t in todo}) == 2


def test_multilabel_cells_metrics_and_comparison():
    assert parse_labels('["b", "a"]') == ["a", "b"] == parse_labels("b | a") and parse_labels(None) == [] and parse_labels("one") == ["one"]
    assert infer_task(pd.Series(['["a"]', '["a", "b"]', "[]"])) == "multilabel"
    import numpy as np

    y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    p = np.array([[.9, .1], [.8, .7], [.6, .9], [.2, .1]])
    r = multilabel_report(y, p, ["a", "b"], None, list("wxyz"))
    assert r["accuracy"] == 0.75 and r["micro_f1"] == pytest.approx(8 / 9) and r["mistakes"][0]["pred"] == "a, b"
    big = np.tile(y, (60, 1))
    res = compare_multilabel(big, np.zeros_like(big), big, draws=300)
    assert res["verdict"].startswith("B is better")


def test_golden_tolerance_and_one_bad_case_does_not_hide_the_rest():
    assert PipelineConfig(evaluate={"golden": [{"input": "x", "expected": 2, "tolerance": 0.5}]}).model_dump()["evaluate"]["golden"][0]["tolerance"] == 0.5

    def predict(rows):
        if any(r == "bad" for r in rows):
            raise ValueError("The input needs an object")
        return [{"value": 2.3} for _ in rows]

    g = run_golden([{"input": "ok", "expected": 2, "tolerance": 0.5}, {"input": "bad", "expected": 1}, {"input": "ok", "expected": 2}], predict, "regression")
    assert [c["passed"] for c in g["cases"]] == [True, False, False] and "object" in g["cases"][1]["error"]


# ---------------------------------------------------------------------------------------------- releases
def test_release_stages_gates_and_rollback(fx):
    fake_run(fx, 1)
    fake_run(fx, 2)
    fake_run(fx, 3, gates_ok=False)
    fx.release_model("Router", 1, "production")
    assert fx.release_model("Router", 2, "production", "better")["version"] == 2
    assert {r["run_id"]: r["stage"] for r in fx.list_releases("router")} == {1: "archived", 2: "production"}
    with pytest.raises(ValueError, match="fails its gates"):
        fx.release_model("Router", 3, "production")
    with pytest.raises(ValueError, match="production version"):
        fx.delete("run", "2")
    assert fx._run_ref(None, "Router") == 2
    assert fx.rollback_model("router", "2 was slow")["run_id"] == 1 and fx._run_ref(None, "router") == 1
    with pytest.raises(ValueError, match="no earlier"):
        fx.rollback_model("router")


def test_run_settings_go_back_into_a_pipeline(fx):
    fake_run(fx, 1)
    p = fx.create_pipeline("Target", fx.ds, config={"train": {"epochs": 2}})["id"]
    doc = fx.apply_run(1, p)
    assert doc["config"]["train"]["epochs"] == 20 and doc["name"] == "Target" and "run 1" in fx.pipeline_history(p)[0]["note"]
    assert fx.apply_run(1)["name"] == "run 1"
    fx.annotate_run(1, "keep", True)
    assert fx.list_runs()[0]["notes"] == "keep" and fx.get_run(1)["starred"]


# ---------------------------------------------------------------------------------------------- backups
def test_backup_moves_a_workspace_without_overwriting(fx, tmp_path):
    fake_run(fx, 1)
    p = fx.create_pipeline("Move me", fx.ds)["id"]
    fx.release_model("Router", 1, "production")
    j = wait_job(fx, fx.backup_workspace()["job_id"])
    assert j["status"] == "done", j["error"]
    zpath = fx.backup_file(j["result"]["backup"])
    with zipfile.ZipFile(zpath) as z:
        assert not [n for n in z.namelist() if n.endswith(".pt") or "settings" in n]
    other = make_factory(tmp_path / "ws2", tmp_path / "data")
    try:
        with open(zpath, "rb") as f:
            name = other.upload_backup("mine.zip", f)["backup"]
        res = wait_job(other, other.restore_backup(name)["job_id"])["result"]
        assert res["datasets"] == [fx.ds] and res["pipelines"] == [p] and res["releases"] == 1
        new = res["runs"]["1"]
        assert other.get_run(new)["status"] == "done" and other._run_ref(None, "router") == new
        again = wait_job(other, other.restore_backup(name)["job_id"])["result"]
        assert not again["datasets"] and not again["pipelines"] and len(other.list_datasets()) == 1
    finally:
        other.close()


@pytest.mark.parametrize("entry", ["../evil.json", "runs/00001/../../../evil", "settings.json", "runs/00001/checkpoints/state.pt", "/etc/x"])
def test_restore_refuses_unsafe_backups(fx, tmp_path, entry):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("msmf-backup.json", json.dumps({"contents": {"datasets": [], "pipelines": [], "runs": []}}))
        z.writestr(entry, "x")
    with open(bad, "rb") as f:
        name = fx.upload_backup("bad.zip", f)["backup"]
    j = wait_job(fx, fx.restore_backup(name)["job_id"])
    assert j["status"] == "failed" and "should not" in j["error"]


# ---------------------------------------------------------------------------------------------- plugins
def test_plugins_are_on_by_default_and_listed_without_running(tmp_path, monkeypatch, fx):
    d = tmp_path / "plugins"
    d.mkdir()
    (d / "p.py").write_text("PLUGIN = {'name': 'p', 'summary': 's', 'options': {}}\nraise SystemExit('ran')\ndef build(i, o, x): pass\n")
    (d / "broken.py").write_text("x = 1\n")
    monkeypatch.setenv("MSMF_PLUGINS_DIR", str(d))
    cfg = PipelineConfig(dataset_id=fx.ds, fields={"inputs": ["text"], "target": "label"}, model={"template": "plugin", "plugin": "p"}).model_dump()
    monkeypatch.setenv("MSMF_PLUGINS", "off")
    assert plugins.list_plugins() == []
    with pytest.raises(ValueError, match="Plugins are off"):
        fx.train(config=cfg)
    monkeypatch.delenv("MSMF_PLUGINS")
    got = {p["name"]: p["error"] for p in plugins.list_plugins()}
    assert got["p"] is None and "PLUGIN" in got["broken"]
    fake_run(fx, 1)
    (fx.ws.run_dir(1) / "plugin.py").write_text("PLUGIN = {}\ndef build(i, o, x): pass\n")  # as a restored backup could carry
    with pytest.raises(ValueError, match="not installed here"):
        plugins.check_run_plugin(fx.ws.run_dir(1))
