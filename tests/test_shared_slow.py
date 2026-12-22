"""Small real training runs for resume, multi-label, repeats, plugins, batch prediction and extra evaluation sets."""

from __future__ import annotations

import json
import random
import time

import pandas as pd
import pytest
from conftest import text_rows, wait_job, wait_run

pytestmark = pytest.mark.slow
CPU = {"model": {"hidden": [{"units": 16}]}, "train": {"device": "cpu", "epochs": 4, "lr": 0.01, "batch_size": 64, "patience": 50}}


def test_resume_batch_predict_errors_correct_and_compare(fx, tmp_path):
    p = fx.create_pipeline("Resume", fx.ds, ["text"], "label", config={**CPU, "train": {**CPU["train"], "epochs": 1000}, "evaluate": {"threshold": 0.99}})["id"]
    run = fx.train(p)["id"]
    deadline = time.time() + 120
    while (fx.get_run(run).get("progress") or {}).get("epoch", 0) < 2 and time.time() < deadline:
        time.sleep(0.2)
    fx.stop_run(run)
    r = wait_run(fx, run)
    assert r["status"] == "stopped", r
    done = r["progress"]["epoch"]
    with pytest.raises(ValueError, match="already completed"):
        fx.resume_run(run, 1)
    assert fx.resume_run(run, done + 3)["resumes_after_epoch"] >= done
    r = wait_run(fx, run)
    assert r["status"] == "done", r.get("error")
    epochs = [e["epoch"] for e in fx.get_run(run, history=True)["history"]]
    assert epochs == list(range(1, len(epochs) + 1)) and len(epochs) == done + 3  # no epoch trained twice
    assert not (fx.ws.run_dir(run) / "checkpoints" / "state.pt").exists()
    with pytest.raises(ValueError, match="nothing to resume"):
        fx.resume_run(run)

    a = fx.predict(run, ["refund my invoice", "zzz"], threshold=0.0)["predictions"]
    b = fx.predict(run, ["refund my invoice", "zzz"], threshold=1.0)["predictions"]
    assert not a[0]["clarify"] and b[1]["clarify"]
    j = wait_job(fx, fx.predict_dataset(run, fx.ds, "test")["job_id"])
    assert j["status"] == "done" and j["result"]["rows"] == 80, j
    assert "predicted" in fx.read_run_file(run, j["result"]["file"])["content"].splitlines()[0]

    d = tmp_path / "data" / "real"
    d.mkdir()
    (d / "real.jsonl").write_text("".join(json.dumps(x) + "\n" for x in text_rows(40, 9)), encoding="utf-8")
    real = fx.link_dataset(str(d), "real")["id"]
    second = wait_run(fx, fx.train(p, patch={"train": {"epochs": 2, "seed": 5}})["id"])
    sets = [wait_job(fx, fx.evaluate_run(x, real)["job_id"])["result"]["set"] for x in (run, second["id"])]
    assert sets[0] == sets[1] and fx.compare_runs(run, second["id"], sets[0])["n"] == 40
    errs = fx.get_errors(run, sets[0], only_wrong=False, limit=3)
    row = errs["rows"][0]
    fixed = fx.correct_dataset(errs["dataset_id"], [{"split": row["src_split"], "row": row["src_row"], "label": "other"}], target="label")
    old = fx.datasets.load(real, row["src_split"])
    assert old["text"][row["src_row"]] == row["input"]
    assert fx.datasets.load(fixed["id"], row["src_split"])["label"][row["src_row"]] == "other"


def test_multilabel_trains_predicts_exports_and_compares(fx, tmp_path):
    rng = random.Random(0)
    words = {"money": "refund invoice", "bug": "crash error", "love": "great thanks"}
    d = tmp_path / "data" / "ml"
    d.mkdir()
    for split, n in (("train", 400), ("dev", 80), ("test", 80)):
        rows = []
        for i in range(n):
            tags = [t for t in words if rng.random() < 0.5]
            rows.append({"text": " ".join([w for t in tags for w in words[t].split()] + [f"n{rng.randint(0, 5000)}", "hello"]), "tags": tags})
        (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ds = fx.link_dataset(str(d), "tags")["id"]
    p = fx.create_pipeline("Tags", ds, ["text"], "tags", task="multilabel",
                           config={**CPU, "train": {**CPU["train"], "epochs": 12},
                                   "evaluate": {"golden": [{"input": "hello refund invoice crash error", "expected": ["bug", "money"]}]}})["id"]
    assert fx.estimate_for(p)["out_dim"] == 3
    r = wait_run(fx, fx.train(p)["id"])
    assert r["status"] == "done", r.get("error")
    ev = fx.get_evaluation(r["id"])
    assert ev["summary"]["micro_f1"] > 0.9 and ev["golden"]["passed"] == 1, ev
    assert fx.predict(r["id"], ["hello great thanks refund invoice"])["predictions"][0]["labels"] == ["love", "money"]
    assert fx.compare_runs(r["id"], r["id"])["verdict"].startswith("no clear")
    assert fx.get_errors(r["id"], only_wrong=False, true_label="bug")["total"] > 10
    assert "Micro F1" in fx.model_card(r["id"])
    j = wait_job(fx, fx.export(r["id"], ["onnx", "package"])["job_id"])
    assert j["status"] == "done", j["error"]
    assert "parity" in json.dumps(j["result"])


def test_repeat_over_folds_with_a_plugin_network(fx):
    fx.save_plugin("tiny", "PLUGIN = {'name': 'tiny', 'summary': 'one hidden layer', 'options': {'width': 8}}\n"
                               "def build(i, o, options):\n    from torch import nn\n"
                               "    return nn.Sequential(nn.Linear(i, options['width']), nn.ReLU(), nn.Linear(options['width'], o))\n")
    p = fx.create_pipeline("Folds", fx.ds, ["text"], "label", template="plugin", config={**CPU, "model": {"plugin": "tiny", "plugin_options": {"width": 12}}})["id"]
    j = wait_job(fx, fx.repeat_training(p, seeds=1, folds=2)["job_id"])
    res = j["result"]
    assert j["status"] == "done" and [r["status"] for r in res["runs"]] == ["done", "done"], res
    assert res["scores"]["dev"]["macro_f1"]["n"] == 2
    run = res["runs"][0]["run_id"]
    assert fx.dryrun(fx.get_pipeline(p)["config"])["trainable"] > 0
    fx.delete_plugin("tiny")  # the run keeps its own copy
    assert fx.predict(run, ["refund my invoice"])["predictions"][0]["label"]


def test_regression_golden_tolerance_and_object_inputs(fx, tmp_path):
    d = tmp_path / "data" / "reg"
    d.mkdir()
    rng = random.Random(1)
    for split, n in (("train", 400), ("dev", 60), ("test", 60)):
        rows = [{"a": rng.random(), "b": rng.random()} for _ in range(n)]
        pd.DataFrame([{**r, "y": 3 * r["a"] - r["b"] + rng.random() * 0.01} for r in rows]).to_csv(d / f"{split}.csv", index=False)
    ds = fx.link_dataset(str(d), "reg")["id"]
    gold = [{"input": '{"a": 1, "b": 0}', "expected": 3, "tolerance": 0.6}, {"input": "just text", "expected": 1}]
    p = fx.create_pipeline("Reg", ds, ["a", "b"], "y", task="regression", config={**CPU, "train": {**CPU["train"], "epochs": 30}, "evaluate": {"golden": gold}})["id"]
    r = wait_run(fx, fx.train(p)["id"])
    assert r["status"] == "done", r.get("error")
    g = fx.evaluation_raw(r["id"])["golden"]
    assert [c["passed"] for c in g["cases"]] == [True, False] and g["cases"][1]["error"]
