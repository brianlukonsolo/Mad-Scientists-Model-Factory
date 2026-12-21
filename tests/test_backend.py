"""Backend tests on small synthetic data. Run with: pytest"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from msmf.api.app import create_app
from msmf.config import load_settings
from msmf.data.datasets import DataError, DatasetStore, default_name, infer_task
from msmf.eval.metrics import classification_report
from msmf.models.builder import build, estimate, layer_table
from msmf.models.features import Featurizer
from msmf.models.spec import FeatureSpec, LayerSpec, ModelSpec
from msmf.store import Workspace

WORDS = {"billing": "invoice refund charge payment card", "tech": "error crash login bug install", "sales": "price quote demo plan upgrade"}


def make_rows(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = rng.choice(list(WORDS))
        words = WORDS[label].split() + ["hello", "please", "thanks", "today"]
        text = " ".join(rng.choice(words) for _ in range(8))
        rows.append({"id": i, "text": text, "label": label, "region": rng.choice(["north", "south"]), "size": rng.random() * 10})
    return rows


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "support" / "data"
    d.mkdir(parents=True)
    for name, n, seed in (("train", 600, 1), ("dev", 120, 2), ("test", 150, 3), ("holdout", 80, 4)):
        with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in make_rows(n, seed):
                f.write(json.dumps(r) + "\n")
    (d / "config.json").write_text(json.dumps({"note": "not data"}))
    return d


@pytest.fixture()
def settings(tmp_path: Path, data_dir: Path):
    s = load_settings(tmp_path / "ws")
    s.allowed_roots = [str(tmp_path)]
    s.save()
    return s


def test_layer_table_counts_parameters():
    spec = ModelSpec(hidden=[LayerSpec(units=8), LayerSpec(units=4)], norm="none")
    rows = layer_table(spec, 10, 3)
    assert [r["units"] for r in rows] == [10, 8, 4, 3]
    assert sum(r["params"] for r in rows) == (10 * 8 + 8) + (8 * 4 + 4) + (4 * 3 + 3)
    torch = pytest.importorskip("torch")
    model = build(spec, 10, 3)
    assert sum(p.numel() for p in model.parameters()) == sum(r["params"] for r in rows)
    assert model(torch.zeros(2, 10)).shape == (2, 3)


def test_estimate_warns_when_model_is_large_for_data():
    est = estimate(ModelSpec(), 20000, 5, 128, train_rows=1000)
    assert est["trainable"] > 50 * 1000 and est["warnings"]


def test_link_folder_profiles_and_skips(settings, data_dir):
    ds = DatasetStore(Workspace(settings.workspace), settings)
    m = ds.link(str(data_dir))
    assert m["name"] == "support data"
    assert m["splits"] == {"train": 600, "dev": 120, "test": 150}
    assert m["extra_sets"] == {"holdout": 80}
    assert [s["name"] for s in m["skipped"]] == ["config.json"]
    assert m["suggest"]["inputs"] == ["text"] and m["suggest"]["target"] == "label" and m["suggest"]["slice"] == "region"
    assert ds.link(str(data_dir))["version"] == 1  # same files, same version


def test_link_outside_allowed_roots_is_refused(settings, tmp_path):
    settings.allowed_roots = [str(tmp_path / "support")]
    ds = DatasetStore(Workspace(settings.workspace), settings)
    with pytest.raises(DataError):
        ds.link(str(tmp_path))


def test_random_split_is_stratified_and_reproducible(settings, data_dir):
    ds = DatasetStore(Workspace(settings.workspace), settings)
    m = ds.link(str(data_dir / "train.jsonl"))
    fields = {"inputs": ["text"], "target": "label"}
    a, _ = ds.materialize(m["id"], fields, {"mode": "random", "dev": 0.1, "test": 0.1, "seed": 7}, "classification")
    b, _ = ds.materialize(m["id"], fields, {"mode": "random", "dev": 0.1, "test": 0.1, "seed": 7}, "classification")
    assert len(a["train"]) + len(a["dev"]) + len(a["test"]) == 600
    assert a["test"]["id"].tolist() == b["test"]["id"].tolist()


def test_featurizer_round_trip():
    df = pd.DataFrame(make_rows(200, 5))
    cols = [{"name": "text", "kind": "text"}, {"name": "size", "kind": "numeric"}, {"name": "region", "kind": "category"}]
    f = Featurizer.plan(FeatureSpec(max_features=500), cols, ["text", "size", "region"]).fit(df)
    g = Featurizer.from_dict(json.loads(json.dumps(f.to_dict())))
    assert np.allclose(f.transform(df).toarray(), g.transform(df).toarray())
    assert f.dim == g.dim


def test_classification_report_numbers():
    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.array([[.9, .05, .05], [.4, .5, .1], [.1, .8, .1], [.2, .7, .1], [.1, .1, .8], [.6, .2, .2]])
    r = classification_report(y, probs, ["a", "b", "c"], np.array(list("xxyyxy")), [str(i) for i in range(6)], threshold=0.6)
    assert r["correct"] == 4 and r["accuracy"] == pytest.approx(4 / 6)
    assert r["confusion"][0] == [1, 1, 0]
    assert r["abstention"]["routed"] + r["abstention"]["clarified"] == 6
    assert {s["name"] for s in r["slices"]} == {"x", "y"}


def test_infer_task():
    assert infer_task(pd.Series(["a", "b"])) == "classification"
    assert infer_task(pd.Series(np.linspace(0, 1, 100))) == "regression"


def test_default_name(tmp_path):
    assert default_name(tmp_path / "proj" / "data") == "proj data"


@pytest.mark.slow
def test_api_trains_and_evaluates_end_to_end(settings, data_dir):
    pytest.importorskip("torch")
    c = TestClient(create_app(settings))
    m = c.post("/api/datasets/link", json={"path": str(data_dir)}).json()
    cfg = {"name": "test", "dataset_id": m["id"], "fields": {"inputs": ["text"], "target": "label", "slice": "region"},
           "model": {"hidden": [{"units": 32}, {"units": 16}]}, "train": {"epochs": 10, "lr": 0.003, "batch_size": 64, "device": "cpu"}}
    est = c.post("/api/estimate", json=cfg).json()
    assert est["out_dim"] == 3 and est["task"] == "classification"
    run = c.post("/api/runs", json={"config": cfg}).json()
    deadline = time.time() + 180
    while time.time() < deadline:
        r = c.get(f"/api/runs/{run['id']}").json()
        if r["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert r["status"] == "done", r.get("error")
    ev = c.get(f"/api/runs/{run['id']}/eval").json()
    assert set(ev["sets"]) == {"dev", "test", "holdout"}
    assert ev["sets"]["test"]["accuracy"] > 0.8  # the words give the label away
    types = {e["type"] for e in c.get(f"/api/runs/{run['id']}/events").json()["events"]}
    assert {"model", "epoch", "eval", "status"} <= types
