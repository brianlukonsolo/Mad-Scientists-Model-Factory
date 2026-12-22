"""Tests for the 0.2 capabilities: synthetic data, drafts, checks, jobs, the MCP server, new model families,
calibration, gates, golden tests, prediction, export with parity checks, model cards, comparison and sweeps.

Fast tests run by default. Tests marked slow train real models on the CPU; tests marked network download
a small pretrained model from the Hugging Face Hub. Run everything with: pytest -m "slow or not slow"
"""

from __future__ import annotations

import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from msmf.api.app import create_app
from msmf.config import load_settings
from msmf.data import synthetic
from msmf.data.datasets import dataset_card
from msmf.eval.quality import compare_predictions, evaluate_gates, fit_temperature, softmax
from msmf.mcp_service import check_exposure, create_mcp_app
from msmf.service import Factory, deep_merge

WORDS = {"billing": "invoice refund charge payment card", "tech": "error crash login bug install", "sales": "price quote demo plan upgrade"}


def make_rows(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = rng.choice(list(WORDS))
        words = WORDS[label].split() + ["hello", "please", "thanks", "today"]
        rows.append({"id": i, "text": " ".join(rng.choice(words) for _ in range(8)), "label": label, "region": rng.choice(["north", "south"])})
    return rows


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "support" / "data"
    d.mkdir(parents=True)
    for name, n, seed in (("train", 500, 1), ("dev", 100, 2), ("test", 120, 3)):
        with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in make_rows(n, seed))
    h = tmp_path / "support" / "holdout"
    h.mkdir()
    with open(h / "real.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in make_rows(60, 9))
    return d


@pytest.fixture()
def factory(tmp_path: Path, data_dir: Path, monkeypatch):
    monkeypatch.setenv("MSMF_MCP_ALLOWED_HOSTS", "testserver,localhost:*,127.0.0.1:*")
    s = load_settings(tmp_path / "ws")
    s.allowed_roots = [str(tmp_path)]
    s.save()
    f = Factory(s)
    yield f
    f.close()


def wait_run(f: Factory, run_id: int, timeout: float = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = f.get_run(run_id, wait_seconds=5)
        if r["status"] in ("done", "failed", "stopped", "cancelled"):
            return r
    raise AssertionError(f"run {run_id} did not finish")


def wait_job(f: Factory, job_id: str, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = f.get_job(job_id, wait_seconds=5)
        if j["status"] in ("done", "failed", "cancelled", "interrupted"):
            return j
    raise AssertionError(f"job {job_id} did not finish")


# ============================================================================================ synthetic data
TEMPLATE_SPEC = {
    "classes": {
        "greet": {"templates": ["(hi|hello|hey) [there] {name}", "good (morning|evening) {name}", "{name}! long time no see",
                                "nice to meet you {name}", "(howdy|greetings) {name}"]},
        "bye": {"templates": ["(bye|see you|later) {name}", "I have to go {name}", "talk (soon|tomorrow) {name}",
                              "farewell {name}", "(goodnight|cheerio) {name}"]},
    },
    "slots": {"name": ["Ana", "Bo", "Cy", "Di", "Ed", "Flo", "Gus", "Hal", "Ivy", "Jo", "Kim", "Lu"]},
    "rows_per_class": {"train": 60, "dev": 10, "test": 10},
    "noise": {"lowercase": 0.3, "drop_punctuation": 0.3, "typo": 0.0},
    "seed": 3,
}


def test_template_generation_keeps_test_text_and_templates_out_of_train():
    res = synthetic.generate_template(TEMPLATE_SPEC)
    tr, te = res["splits"]["train"], res["splits"]["test"]
    assert len(tr) > 60 and len(te) > 5
    train_text = {synthetic.normalise(r["text"]) for r in tr}
    assert not any(synthetic.normalise(r["text"]) in train_text for r in te)
    assert not ({r["template"] for r in tr} & {r["template"] for r in te})  # templates split by split
    assert {r["label"] for r in tr} == {"greet", "bye"}
    again = synthetic.generate_template(TEMPLATE_SPEC)
    assert [r["text"] for r in again["splits"]["train"]] == [r["text"] for r in tr]  # reproducible


def test_template_preview_is_small():
    p = synthetic.preview_template(TEMPLATE_SPEC)
    assert p["examples"] and p["templates_per_class"] == {"greet": 5, "bye": 5}


def test_tabular_generation_rules_and_formula():
    spec = {"columns": [{"name": "level", "type": "int", "dist": "uniform", "min": 1, "max": 60},
                        {"name": "gold", "dist": "lognormal", "mean": 4, "std": 1},
                        {"name": "power", "formula": "level * 2 + log1p(gold)"}],
            "target": {"name": "tier", "default": "low", "rules": [{"when": "power > 90", "label": "high"}, {"when": "power > 50", "label": "mid"}]},
            "rows": {"train": 400, "dev": 50, "test": 50}, "seed": 1}
    res = synthetic.generate_tabular(spec)
    df = pd.DataFrame(res["splits"]["train"])
    assert set(df["tier"]) == {"low", "mid", "high"}
    assert (df.loc[df["power"] > 90, "tier"] == "high").all()


def test_formulas_cannot_reach_python():
    with pytest.raises(synthetic.GenerationError):
        synthetic.safe_eval("().__class__.__bases__", {})
    with pytest.raises(synthetic.GenerationError):
        synthetic.safe_eval("__import__('os')", {})


def test_llm_generation_with_a_mocked_model():
    labels = {"trade": ["what do you sell", "can I buy a sword", "how much for the shield", "I want to sell herbs", "show me your wares",
                        "any potions for sale", "buying arrows", "I'll trade gems", "what's the price", "sell me bread", "need a new bow",
                        "got armor to sell"],
              "quest": ["got any jobs", "need help with anything", "any work for me", "is there a quest", "who needs a hero",
                        "I seek adventure", "any monsters to slay", "can I help the village", "where is the danger", "task for me?",
                        "I want a mission", "point me to trouble"]}

    def fake_chat(settings, messages, temperature, seed, **kw):
        prompt = messages[-1]["content"]
        if "Which label" in prompt or "label each" in prompt.lower() or "Labels:" in prompt:
            lines = [l for l in prompt.splitlines() if l[:1].isdigit()]
            out = []
            for l in lines:
                text = l.split(".", 1)[1].strip().strip('"').lower()
                out.append("trade" if any(text == t for t in labels["trade"]) else "quest")
            return json.dumps(out)
        lab = "trade" if '"trade"' in prompt else "quest"
        rng = random.Random(seed)
        return json.dumps(rng.sample(labels[lab], 6))

    spec = {"task_description": "lines a player says to an NPC",
            "classes": {"trade": {"description": "wants to buy or sell"}, "quest": {"description": "asks for work"}},
            "rows_per_class": {"train": 6, "dev": 2, "test": 2}, "per_call": 6, "verify": True, "seed": 5}
    res = synthetic.generate_llm(spec, chat_fn=fake_chat)
    tr = res["splits"]["train"]
    assert {r["label"] for r in tr} == {"trade", "quest"}
    train_text = {synthetic.normalise(r["text"]) for r in tr}
    assert not any(synthetic.normalise(r["text"]) in train_text for r in res["splits"]["test"])
    assert res["report"]["generator"] == "llm" and res["report"]["calls"] >= 2


def test_llm_host_allow_list(monkeypatch):
    monkeypatch.setenv("MSMF_LLM_ALLOWED_HOSTS", "localhost")
    with pytest.raises(synthetic.GenerationError):
        synthetic.llm_settings({"endpoint": "https://api.example.com/v1"})


def test_generate_dataset_job_registers_a_synthetic_dataset(factory):
    job = factory.generate_dataset("template", TEMPLATE_SPEC, name="greetings")
    j = wait_job(factory, job["job_id"])
    assert j["status"] == "done", j.get("error")
    ds_id = j["result"]["dataset_id"]
    m = factory.get_dataset(ds_id, target="label")
    assert m["synthetic"] and m["splits"]["train"] > 60 and m["generation"]["generator"] == "template"
    card = factory.dataset_card(ds_id)
    assert "synthetic" in card.lower() and "| train |" in card


# ============================================================================================ drafts, checks, cards
def test_drafts_and_checks_find_leaks_and_conflicts(factory):
    train = [{"text": f"refund my order number {i}", "label": "billing"} for i in range(30)]
    train += [{"text": f"the app crashes on screen {i}", "label": "tech"} for i in range(30)]
    train += [{"text": "refund my order number 3", "label": "tech"}]  # same text, other label
    factory.write_rows("support", "train", train)
    factory.write_rows("support", "dev", [{"text": "refund my order number 3!", "label": "billing"},
                                          {"text": "the app crashes on screen 77", "label": "tech"}])
    factory.write_rows("support", "test", [{"text": "refund my order number 5", "label": "billing"},
                                           {"text": "login fails", "label": "tech"}])
    res = factory.finalize_dataset("support", name="support draft", license="CC0-1.0")
    report = factory.check_dataset(res["id"], ["text"], "label")
    texts = " ".join(c["text"] for c in report["checks"])
    assert "more than one label" in texts
    assert "same input as a training row" in texts  # test repeats a training input
    assert report["verdict"] == "block"  # a leaked test row makes the score meaningless
    m = factory.get_dataset(res["id"])
    assert m["license"] == "CC0-1.0" and m["synthetic"]


def test_dataset_card_lists_columns():
    m = {"id": "x-v1", "name": "x", "version": 1, "created": "now", "source": {"kind": "link", "path": "/data/x"}, "license": None,
         "splits": {"train": 10}, "columns": [{"name": "text", "kind": "text", "unique": 10, "missing": 0, "examples": ["hi"]}]}
    card = dataset_card(m, {"classes": [{"label": "a", "count": 10}]}, "label")
    assert "`text`" in card and "No licence" in card and "| a | 10 |" in card


# ============================================================================================ quality helpers
def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    logits = rng.normal(0, 1, (600, 3))
    logits[np.arange(600), y] += 1.0
    logits *= 6  # badly overconfident
    t = fit_temperature(logits, y)
    assert t > 2
    from msmf.eval.quality import ece

    assert ece(softmax(logits, t), y) < ece(softmax(logits), y)


def test_gates_and_comparison():
    rep = {"test": {"macro_f1": 0.9, "per_class": [{"label": "a", "recall": 0.5}], "calibration": {"ece": 0.04}}}
    g = evaluate_gates([{"metric": "macro_f1", "op": ">=", "value": 0.85, "set": "test"},
                        {"metric": "recall:a", "op": ">=", "value": 0.8, "set": "test"},
                        {"metric": "ece", "op": "<=", "value": 0.05, "set": "test"}], rep, None, None)
    assert [r["passed"] for r in g["results"]] == [True, False, True] and g["passed"] is False
    y = np.array([0, 1] * 200)
    a = y.copy()
    a[:120] = 1 - a[:120]
    res = compare_predictions(y, a, y.copy(), ["x", "y"], draws=500)
    assert res["verdict"].startswith("B is better") and res["mcnemar"]["p_value"] < 0.001


def test_deep_merge_replaces_lists_and_merges_dicts():
    base = {"train": {"lr": 1, "epochs": 2}, "model": {"hidden": [1, 2]}}
    out = deep_merge(base, {"train": {"lr": 3}, "model": {"hidden": [9]}})
    assert out == {"train": {"lr": 3, "epochs": 2}, "model": {"hidden": [9]}} and base["train"]["lr"] == 1


# ============================================================================================ jobs
def test_jobs_report_progress_results_and_cancel(factory):
    def work(ctx):
        for i in range(3):
            ctx.progress(i, 3, "step")
        return {"answer": 42}

    j = wait_job(factory, factory.jobs.submit("demo", {}, work)["id"])
    assert j["status"] == "done" and j["result"] == {"answer": 42}

    def slow(ctx):
        for _ in range(200):
            time.sleep(0.05)
            ctx.check()

    job = factory.jobs.submit("slow", {}, slow)
    time.sleep(0.3)
    factory.cancel_job(job["id"])
    assert wait_job(factory, job["id"])["status"] == "cancelled"


# ============================================================================================ MCP server
def mcp_call(c: TestClient, method: str, params: dict | None = None, id_: int = 1) -> dict:
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"}
    r = c.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}})
    assert r.status_code == 200, r.text
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        data = [l[5:].strip() for l in r.text.splitlines() if l.startswith("data:")]
        msgs = [json.loads(d) for d in data if d]
        return next(m for m in msgs if m.get("id") == id_)
    return r.json()


def tool(c: TestClient, name: str, args: dict | None = None) -> dict:
    res = mcp_call(c, "tools/call", {"name": name, "arguments": args or {}})
    assert "result" in res, res
    return res["result"]


def tool_json(c: TestClient, name: str, args: dict | None = None):
    res = tool(c, name, args)
    assert not res.get("isError"), res
    if res.get("structuredContent") is not None:
        sc = res["structuredContent"]
        return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc
    text = res["content"][0]["text"]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def test_mcp_lists_tools_and_runs_the_data_steps(factory, data_dir):
    app = create_app(factory.settings, factory)
    with TestClient(app) as c:
        init = mcp_call(c, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}})
        assert init["result"]["serverInfo"]["name"] == "msmf"
        names = [t["name"] for t in mcp_call(c, "tools/list")["result"]["tools"]]
        for n in ("msmf_guide", "msmf_generate_dataset", "msmf_download_dataset", "msmf_train", "msmf_get_run", "msmf_get_evaluation",
                  "msmf_compare_runs", "msmf_export_model", "msmf_update_model_card", "msmf_start_sweep", "msmf_delete"):
            assert n in names
        assert all(n.startswith("msmf_") for n in names) and len(names) >= 30
        tools = {t["name"]: t for t in mcp_call(c, "tools/list")["result"]["tools"]}
        assert tools["msmf_delete"]["annotations"]["destructiveHint"] is True
        assert tools["msmf_get_evaluation"]["annotations"]["readOnlyHint"] is True

        assert "msmf_link_dataset" in tool_json(c, "msmf_guide")
        ds = tool_json(c, "msmf_link_dataset", {"path": str(data_dir), "name": "support"})
        assert ds["splits"]["train"] == 500
        p = tool_json(c, "msmf_create_pipeline", {"name": "Support", "dataset_id": ds["id"], "template": "linear"})
        assert p["template"] == "linear" and p["config"]["train"]["lr"] == 1e-3 and p["target"] == "label"
        est = tool_json(c, "msmf_estimate", {"pipeline_id": p["id"]})
        assert est["out_dim"] == 3 and est["trainable"] > 0
        upd = tool_json(c, "msmf_update_pipeline", {"pipeline_id": p["id"], "patch": {"train": {"epochs": 3}}})
        assert upd["config"]["train"]["epochs"] == 3
        chk = tool_json(c, "msmf_check_dataset", {"dataset_id": ds["id"]})
        assert chk["verdict"] in ("ok", "warn")

        # Errors come back as tool errors the agent can read, not protocol failures.
        bad = tool(c, "msmf_get_run", {"run_id": 999})
        assert bad["isError"] and "does not exist" in bad["content"][0]["text"]
        refuse = tool(c, "msmf_delete", {"kind": "dataset", "id": ds["id"]})
        assert refuse["isError"] and "confirm" in refuse["content"][0]["text"]

        res = mcp_call(c, "resources/read", {"uri": "msmf://guide/synthetic"})
        assert "template" in res["result"]["contents"][0]["text"]
        prompts = mcp_call(c, "prompts/list")["result"]["prompts"]
        assert prompts[0]["name"] == "build_text_classifier"


def test_mcp_token_is_enforced(factory, monkeypatch):
    monkeypatch.setenv("MSMF_MCP_TOKEN", "s3cret")
    app = create_app(factory.settings, factory)
    with TestClient(app) as c:
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                   headers={"Accept": "application/json, text/event-stream"})
        assert r.status_code == 401
        headers = {"Accept": "application/json, text/event-stream", "Authorization": "Bearer s3cret", "MCP-Protocol-Version": "2025-06-18"}
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}, headers=headers)
        assert r.status_code == 200



def test_mcp_only_server_serves_tools_and_nothing_else(factory, monkeypatch):
    monkeypatch.setenv("MSMF_MCP_TOKEN", "old-token, new-token")
    monkeypatch.setenv("MSMF_MCP_TENANT_ID", "Orion")
    app = create_mcp_app(factory.settings, factory)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    base = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
    with TestClient(app) as c:
        health = c.get("/health")
        assert health.status_code == 200 and health.json()["service"] == "msmf"
        assert c.post("/mcp", json=body, headers=base).status_code == 401
        assert c.post("/mcp", json=body, headers={**base, "Authorization": "Bearer wrong"}).status_code == 401
        for token in ("old-token", "new-token"):  # both accepted while a token is rotated
            r = c.post("/mcp", json=body, headers={**base, "Authorization": f"Bearer {token}", "x-tenant-id": "Orion"})
            assert r.status_code == 200, r.text
        names = [t["name"] for t in r.json()["result"]["tools"]] if r.headers["content-type"].startswith("application/json") else \
            [t["name"] for t in json.loads(next(l[5:] for l in r.text.splitlines() if l.startswith("data:")))["result"]["tools"]]
        assert len(names) >= 30 and all(n.startswith("msmf_") for n in names)
        auth = {**base, "Authorization": "Bearer new-token"}
        assert c.post("/mcp", json=body, headers={**auth, "x-tenant-id": "Andromeda"}).status_code == 403
        assert c.post("/mcp", json=body, headers={**auth, "Host": "evil.example"}).status_code == 421
        # No web app and no REST API: only the tools are served.
        assert c.get("/api/system", headers=auth).status_code == 404
        assert c.get("/", headers=auth).status_code == 404


def test_mcp_only_server_needs_a_token_beyond_this_computer(monkeypatch):
    monkeypatch.delenv("MSMF_MCP_TOKEN", raising=False)
    check_exposure("127.0.0.1")
    with pytest.raises(SystemExit, match="MSMF_MCP_TOKEN"):
        check_exposure("0.0.0.0")
    monkeypatch.setenv("MSMF_MCP_TOKEN", "s3cret")
    check_exposure("0.0.0.0")


def test_the_msmf_folder_carries_its_own_requirements():
    # Agent platforms (BOTIS) copy only the msmf folder, so what it needs to install must live inside it.
    import tomllib

    folder = Path(__file__).resolve().parents[1] / "msmf"
    project = tomllib.loads((folder.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["tool"]["setuptools"]["dynamic"]["dependencies"]["file"] == ["msmf/requirements.txt"]
    reqs = [l.strip() for l in (folder / "requirements.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert any(r.startswith("mcp") for r in reqs) and any(r.startswith("uvicorn") for r in reqs)
    torch = (folder / "requirements-torch.txt").read_text(encoding="utf-8")
    assert "--index-url https://download.pytorch.org/whl/" in torch and "torch==" in torch
    assert (folder / "__main__.py").exists()

# ============================================================================================ training end to end
@pytest.mark.slow
def test_full_loop_train_gate_golden_predict_export_card_compare(factory, data_dir, tmp_path):
    ds = factory.link_dataset(str(data_dir), "support")
    golden = [{"input": "invoice refund charge", "expected": "billing"}, {"input": "crash login bug", "expected": "tech"}]
    p = factory.create_pipeline("Support linear", ds["id"], ["text"], "label", "linear",
                                config={"features": {"analyzer": "both", "max_features": 3000},
                                        "train": {"epochs": 8, "device": "cpu", "lr": 0.01},
                                        "evaluate": {"gates": [{"metric": "macro_f1", "op": ">=", "value": 0.8}], "golden": golden}})
    r1 = wait_run(factory, factory.train(p["id"])["id"])
    assert r1["status"] == "done", r1.get("error")
    s = r1["summary"]
    assert s["gates"]["passed"] is True and s["golden"]["passed"] == 2
    assert s["calibration"]["temperature"] > 0

    ev = factory.get_evaluation(r1["id"], sections=["summary", "baseline", "per_class", "calibration"])
    assert ev["summary"]["macro_f1"] > ev["baseline"]["macro_f1"] + 0.3
    errs = factory.get_errors(r1["id"], only_wrong=False, limit=5)
    assert errs["total"] == 120 and len(errs["rows"]) == 5

    pred = factory.predict(r1["id"], ["refund my payment", "the install has a bug"])
    assert [x["label"] for x in pred["predictions"]] == ["billing", "tech"]

    # A second, different model on the same rows, compared row by row.
    p2 = factory.create_pipeline("Support mlp", ds["id"], ["text"], "label", "mlp",
                                 config={"model": {"hidden": [{"units": 32}]}, "train": {"epochs": 4, "device": "cpu", "lr": 0.003}})
    r2 = wait_run(factory, factory.train(p2["id"])["id"])
    cmp = factory.compare_runs(r1["id"], r2["id"])
    assert cmp["n"] == 120 and "verdict" in cmp

    # Score the run on a separate real dataset.
    real = factory.link_dataset(str(tmp_path / "support" / "holdout"), "support real")
    j = wait_job(factory, factory.evaluate_run(r1["id"], real["id"])["job_id"])
    assert j["status"] == "done", j.get("error")
    assert j["result"]["summary"]["n"] == 60
    assert j["result"]["set"] in factory.get_evaluation(r1["id"])["other_sets"]

    # Export, with parity checks and a self-tested package.
    j = wait_job(factory, factory.export(r1["id"], ["onnx", "onnx-int8", "json", "package"])["job_id"])
    assert j["status"] == "done", j.get("error")
    ex = j["result"]
    assert ex["onnx"]["parity"]["max_abs_diff"] < 1e-3 and ex["onnx"]["parity"]["label_agreement"] == 1.0
    assert ex["onnx-int8"]["parity"]["label_agreement"] > 0.95
    assert ex["package"]["self_test"]["label_agreement"] == 1.0
    zpath = factory.export_file(r1["id"], Path(ex["package"]["file"]).name)
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).name for n in z.namelist()}
    assert {"predict.py", "featurizer.json", "MODEL_CARD.md", "SHA256SUMS", "bundle.json"} <= names

    factory.update_model_card(r1["id"], {"intended_use": "Routing support tickets in tests.", "license": "MIT"})
    card = factory.model_card(r1["id"])
    assert "Routing support tickets in tests." in card and "Macro F1" in card and "Golden tests" in card and "onnx" in card


@pytest.mark.slow
def test_textcnn_trains_and_exports(factory, data_dir):
    ds = factory.link_dataset(str(data_dir), "support")
    p = factory.create_pipeline("Support CNN", ds["id"], ["text"], "label", "textcnn",
                                config={"model": {"embed_dim": 32, "filters": 32, "max_length": 16}, "train": {"epochs": 6, "device": "cpu"}})
    r = wait_run(factory, factory.train(p["id"])["id"])
    assert r["status"] == "done", r.get("error")
    assert r["summary"]["sets"]["test"]["accuracy"] > 0.8
    j = wait_job(factory, factory.export(r["id"], ["onnx", "package"])["job_id"])
    assert j["status"] == "done", j.get("error")
    assert j["result"]["onnx"]["parity"]["label_agreement"] == 1.0
    assert j["result"]["package"]["self_test"]["label_agreement"] == 1.0


@pytest.mark.slow
def test_image_folder_trains_from_scratch(factory, tmp_path):
    from PIL import Image

    root = tmp_path / "support" / "shapes"
    rng = np.random.default_rng(0)
    for split, n in (("train", 24), ("val", 8), ("test", 8)):
        for label, colour in (("red", (220, 30, 30)), ("blue", (30, 30, 220))):
            d = root / split / label
            d.mkdir(parents=True)
            for i in range(n):
                arr = np.clip(np.array(colour) + rng.normal(0, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(d / f"{i}.png")
    ds = factory.link_dataset(str(root), "shapes")
    m = factory.get_dataset(ds["id"])
    assert {c["name"]: c["kind"] for c in m["columns"]}["image"] == "image"
    p = factory.create_pipeline("Shapes", ds["id"], ["image"], "label", "image",
                                config={"model": {"backbone": "resnet18", "pretrained": False, "image_size": 32},
                                        "train": {"epochs": 3, "device": "cpu", "batch_size": 16, "lr": 0.001}})
    r = wait_run(factory, factory.train(p["id"])["id"])
    assert r["status"] == "done", r.get("error")
    j = wait_job(factory, factory.export(r["id"], ["onnx"])["job_id"])
    assert j["status"] == "done", j.get("error")
    assert j["result"]["onnx"]["parity"]["max_abs_diff"] < 1e-2


@pytest.mark.slow
def test_sweep_runs_trials_and_reports_the_best(factory, data_dir):
    ds = factory.link_dataset(str(data_dir), "support")
    p = factory.create_pipeline("Sweep me", ds["id"], ["text"], "label", "linear", config={"train": {"epochs": 2, "device": "cpu"}})
    j = wait_job(factory, factory.start_sweep(p["id"], trials=2)["job_id"], timeout=600)
    assert j["status"] == "done", j.get("error")
    res = j["result"]
    assert len(res["trials"]) == 2 and res["best"]["dev_score"] > 0.5
    runs = factory.list_runs(status="done")
    assert sum(1 for r in runs if (r.get("tags") or {}).get("sweep") == res["sweep"]) == 2


@pytest.mark.slow
@pytest.mark.network
def test_transformer_and_embeddings(factory, data_dir):
    ds = factory.link_dataset(str(data_dir), "support")
    p = factory.create_pipeline("Embeddings", ds["id"], ["text"], "label", "mlp",
                                config={"features": {"kind": "embeddings"}, "model": {"hidden": [{"units": 64}]},
                                        "train": {"epochs": 5, "device": "cpu", "lr": 0.003}})
    r = wait_run(factory, factory.train(p["id"])["id"], timeout=900)
    assert r["status"] == "done", r.get("error")
    j = wait_job(factory, factory.export(r["id"], ["onnx", "package"])["job_id"], timeout=900)
    assert j["status"] == "done", j.get("error")
    assert j["result"]["onnx"]["parity"]["label_agreement"] > 0.99
    assert j["result"]["package"]["self_test"]["label_agreement"] == 1.0

    p = factory.create_pipeline("Transformer", ds["id"], ["text"], "label", "transformer",
                                config={"model": {"max_length": 32}, "train": {"epochs": 1, "batch_size": 32, "device": "cpu"}})
    r = wait_run(factory, factory.train(p["id"])["id"], timeout=1800)
    assert r["status"] == "done", r.get("error")
    assert r["summary"]["sets"]["test"]["accuracy"] > 0.6
    j = wait_job(factory, factory.export(r["id"], ["onnx", "package"])["job_id"], timeout=1800)
    assert j["status"] == "done", j.get("error")
    assert j["result"]["onnx"]["parity"]["label_agreement"] > 0.99
    assert j["result"]["package"]["self_test"]["label_agreement"] == 1.0
