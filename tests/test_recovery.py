"""One bad file, a lost counter or a full disk never stops the rest of MSMF."""

from __future__ import annotations

import errno

from fastapi.testclient import TestClient

from msmf.api.app import create_app
from msmf.store import next_number, read_json, write_json


def test_a_damaged_pipeline_comes_back_from_its_history(fx):
    p = fx.create_pipeline("One", fx.ds)
    fx.update_pipeline(p["id"], {"train": {"lr": 0.5}})
    other = fx.create_pipeline("Two", fx.ds)
    path = fx.ws.pipelines / f"{p['id']}.json"
    for bad in ('{"id": "on', "", "[]", '{"id": 1}', "\x00\x00"):
        path.write_text(bad)
        assert {x["id"] for x in fx.list_pipelines()} == {p["id"], other["id"]}, bad
        assert fx.get_pipeline(p["id"])["config"]["train"]["lr"] == 0.5
    assert list(fx.ws.pipelines.glob("*.damaged-*"))  # kept, never deleted
    fx.delete_pipeline(p["id"])
    assert [x["id"] for x in fx.list_pipelines()] == [other["id"]]  # an old damaged copy does not bring it back


def test_broken_settings_open_with_the_good_parts_kept(fx):
    p = fx.create_pipeline("One", fx.ds)
    path = fx.ws.pipelines / f"{p['id']}.json"
    doc = read_json(path)
    doc["config"]["train"]["lr"] = "fast"
    doc["config"]["model"]["template"] = "linear"
    write_json(path, doc)
    cfg = fx.get_pipeline(p["id"])["config"]
    assert cfg["dataset_id"] == fx.ds and cfg["model"]["template"] == "linear" and cfg["train"]["lr"] < 1


def test_damaged_datasets_runs_jobs_and_settings_do_not_stop_the_lists(fx):
    root = fx.ws.root
    (fx.ws.dataset_dir(fx.ds) / "manifest.json").write_text("{")
    assert fx.datasets.get(fx.ds)["id"] == fx.ds  # from the spare copy
    for sub in ("datasets/x-v1/manifest.json", "runs/00007/run.json", "jobs/job-00003/job.json", "history/gone/000001.json"):
        for bad in ("{", "[1]", "{}"):
            (root / sub).parent.mkdir(parents=True, exist_ok=True)
            (root / sub).write_text(bad)
            with TestClient(create_app(fx.settings, fx), raise_server_exceptions=False) as c:
                for url in ("datasets", "runs", "jobs", "pipelines", "system", "changes", "deleted-pipelines", "activity"):
                    assert c.get(f"/api/{url}").status_code == 200, (sub, bad, url)
    fx.settings.restrict_agents = True
    fx.settings.save()
    fx.settings.settings_file.write_text("{")
    fx.settings._seen = 0
    assert fx.settings.agents_restricted()  # the spare copy keeps a restriction in force


def test_a_lost_counter_does_not_reuse_a_number(fx, tmp_path):
    c = tmp_path / "c.json"
    c.write_text("oops")
    assert next_number(c, lambda n: n < 4) == 4
    assert next_number(c) == 5


def test_an_event_line_cut_off_by_a_crash_hides_nothing_after_it(fx):
    d = fx.ws.run_dir(3)
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text('{"type": "a"}\n{"type": "b\n{"type": "c"}\n{"ty')
    assert [e["type"] for e in fx.read_events(3, 0)] == ["a", "damaged", "c"]
    assert [e["type"] for e in fx.read_events(3, 2)] == ["c"]


def test_an_unexpected_error_is_explained_and_the_server_stays_up(fx, monkeypatch):
    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    with TestClient(create_app(fx.settings, fx), raise_server_exceptions=False) as c:
        monkeypatch.setattr(fx, "list_datasets", full)
        r = c.get("/api/datasets")
        assert r.status_code == 500 and "disk is full" in r.json()["detail"]
        monkeypatch.setattr(fx, "list_datasets", lambda: 1 / 0)
        assert "ZeroDivisionError" in c.get("/api/datasets").json()["detail"]
        monkeypatch.undo()
        assert c.get("/api/datasets").status_code == 200
