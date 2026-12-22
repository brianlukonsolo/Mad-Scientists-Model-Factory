"""Model cards (Mitchell et al. 2019, Hugging Face layout) generated from what a run actually recorded."""

from __future__ import annotations

import json
from pathlib import Path

from ..store import read_json

SECTIONS = ("summary", "intended_use", "out_of_scope", "limitations", "ethics", "authors", "license")



FAMILY_NAME = {"linear": "linear model", "mlp": "dense neural network (MLP)", "textcnn": "text CNN", "transformer": "fine-tuned transformer",
               "image": "image CNN", "plugin": "custom plugin network"}

def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _num(v, d: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def card_data(run_dir: Path) -> dict:
    run = read_json(run_dir / "run.json", {})
    cfg = run.get("config", {})
    evdir = run_dir / "eval"
    return {"run": run, "cfg": cfg, "summary": run.get("summary") or {}, "training": read_json(run_dir / "training.json", {}),
            "labels": read_json(run_dir / "labels.json", {}),
            "reports": {s: read_json(evdir / f"{s}.json") for s in ("dev", "test") if (evdir / f"{s}.json").exists()},
            "extra": {p.stem: read_json(p) for p in sorted(evdir.glob("extra-*.json"))} if evdir.exists() else {},
            "golden": read_json(evdir / "golden.json", {}), "latency": read_json(evdir / "latency.json", {}),
            "exports": read_json(run_dir / "exports" / "exports.json", {}), "edits": read_json(run_dir / "card.json", {})}


def render(run_dir: Path) -> str:
    d = card_data(run_dir)
    run, cfg, s, tr, lab = d["run"], d["cfg"], d["summary"], d["training"], d["labels"]
    edits = {**(cfg.get("card") or {}), **{k: v for k, v in d["edits"].items() if v}}
    model = cfg.get("model", {})
    feats = cfg.get("features", {})
    task = lab.get("task", s.get("task", "classification"))
    labels = lab.get("labels", [])
    test = d["reports"].get("test") or d["reports"].get("dev") or {}
    test_name = "test" if "test" in d["reports"] else "dev"
    tags = ["msmf", task, model.get("template", "")]
    if feats.get("kind") == "embeddings":
        tags.append("sentence-embeddings")
    front = ["---", f"license: {edits.get('license') or 'other'}", "library_name: pytorch", "tags:"] + [f"- {t}" for t in tags if t]
    if model.get("template") == "transformer":
        front.append(f"base_model: {model.get('base_model')}")
    front.append(f"pipeline_tag: {'text-classification' if task != 'regression' and model.get('template') != 'image' else 'image-classification' if model.get('template') == 'image' else 'tabular-regression'}")
    front.append("---")

    family = FAMILY_NAME.get(model.get("template", ""), model.get("template", "model"))
    secs = run.get("seconds")
    L = front + ["", f"# {cfg.get('name', 'Model')} (run {run.get('number') or run.get('id', run_dir.name)})", ""]
    L.append(edits.get("summary") or cfg.get("description") or
             f"{'An' if family[:1].lower() in 'aeiou' else 'A'} {family} that predicts **{cfg.get('fields', {}).get('target', '?')}** "
             f"from {', '.join(cfg.get('fields', {}).get('inputs', []))}.")
    L += ["", "| | |", "|---|---|", f"| Run | `{run.get('id', run_dir.name)}` |", f"| Status | {run.get('status')} |",
          f"| Trained | {run.get('finished', run.get('created', ''))} on {s.get('processor', s.get('device', '?'))} in {f'{secs:.1f}' if isinstance(secs, (int, float)) else '?'} s |",
          f"| Task | {task}{f' over {len(labels)} labels' if labels else ''} |",
          f"| Model family | {family}" + (f" on `{model.get('base_model')}`" if model.get("template") == "transformer" else "")
          + (f" over `{feats.get('encoder')}` embeddings" if feats.get("kind") == "embeddings" and model.get("template") in ("linear", "mlp") else "")
          + (f" ({model.get('backbone')})" if model.get("template") == "image" else "") + " |",
          f"| Trainable parameters | {s.get('trainable', 0):,} |"]
    gates = (s.get("gates") or {})
    release = read_json(Path(run["workspace"]) / "releases.json", {}) if run.get("workspace") else {}
    stage = next((r for r in reversed(release.get("releases", [])) if r["run_id"] == run.get("id")), None)
    if stage:
        L.append(f"| Release stage | {stage['stage']} of `{stage['model']}`" + (f": {stage['notes']}" if stage.get("notes") else "") + " |")
    if gates.get("passed") is not None:
        L.append(f"| Acceptance gates | {'✅ all passed' if gates['passed'] else '❌ some failed'} |")
    L.append("")

    L += ["## Uses", "", "### Intended use", "", edits.get("intended_use") or "_Not written yet. Describe who uses the model and for what._", ""]
    L += ["### Out of scope", "", edits.get("out_of_scope") or "_Not written yet. Name the inputs and decisions this model must not be used for._", ""]

    L += ["## Training data", ""]
    ds = read_json(Path(run.get("workspace", "")) / "datasets" / str(cfg.get("dataset_id")) / "manifest.json", {}) if run.get("workspace") else {}
    L.append(f"- **Dataset:** `{cfg.get('dataset_id')}`" + (f" ({ds.get('name')})" if ds else ""))
    if ds:
        src = ds.get("source") or {}
        L.append(f"- **Source:** {src.get('kind', '?')} {src.get('repo') or src.get('url') or src.get('path') or ''}".rstrip())
        L.append(f"- **Licence:** {ds.get('license') or 'not recorded'}")
        if ds.get("synthetic") or src.get("kind") in ("synthetic", "draft"):
            gen = ds.get("generation") or {}
            L.append(f"- **Synthetic:** yes, generator {gen.get('generator', '?')}" + (f" with {gen.get('model')}" if gen.get("model") else ""))
    if isinstance(tr.get("rows"), int):
        held_out = f" · {test_name} (scored) {test['n']:,}" if test_name == "test" and isinstance(test.get("n"), int) else ""
        dev_rows = tr.get("dev_rows")
        L.append(f"- **Rows:** train {tr['rows']:,} · dev {f'{dev_rows:,}' if isinstance(dev_rows, int) else '?'}{held_out}")
    L += [f"- **Inputs:** {', '.join(cfg.get('fields', {}).get('inputs', []))}", f"- **Target:** {cfg.get('fields', {}).get('target')}", ""]
    if labels:
        L += ["**Labels:** " + ", ".join(f"`{l}`" for l in labels[:60]) + (" …" if len(labels) > 60 else ""), ""]

    L += ["## Training procedure", ""]
    t = cfg.get("train", {})
    L += [f"- Optimiser AdamW, learning rate {t.get('lr')}, weight decay {t.get('weight_decay')}, warmup {t.get('warmup')}, cosine decay",
          (f"- Batch {tr.get('batch', t.get('batch_size'))}, {tr.get('epochs', '?')} of {t.get('epochs')} epochs (best epoch {s.get('best_epoch', '?')}), "
           f"early-stop patience {t.get('patience')}"),
          f"- Seed {t.get('seed')}, class weights {t.get('class_weights')}, label smoothing {t.get('label_smoothing')}",
          f"- Precision {'bf16 mixed' if s.get('device') == 'cuda' and t.get('precision') == 'auto' else 'fp32'} on {s.get('device', '?')}"]
    if feats and model.get("template") in ("linear", "mlp"):
        kind = feats.get("kind") or "tfidf"  # runs from 0.1 predate the kind field and always used word TF-IDF
        L.append(f"- Features: {'TF-IDF' if kind == 'tfidf' else 'sentence embeddings'}"
                 + (f" ({feats.get('analyzer') or 'word'} n-grams, up to {feats.get('max_features', 0):,} terms)" if kind == "tfidf"
                    else f" from `{feats.get('encoder')}`"))
    if model.get("template") == "mlp":
        L.append(f"- Hidden layers: {', '.join(str(h['units']) if isinstance(h, dict) else str(h) for h in model.get('hidden', []))}")
    vers = tr.get("versions") or {}
    if vers:
        L.append("- Software: " + ", ".join(f"{k} {v}" for k, v in vers.items()))
    L.append("")

    L += ["## Evaluation", ""]
    if not test:
        L += ["_No evaluation yet._", ""]
    elif task == "multilabel":
        L += [f"Results on the **{test_name}** set ({test.get('n', 0):,} rows). Brackets are 95% bootstrap intervals.", "",
              "| Metric | Value |", "|---|---:|"]
        for name, key in (("Every label right", "accuracy"), ("Micro F1", "micro_f1"), ("Macro F1", "macro_f1")):
            lo, hi = test.get(f"{key}_ci") or [None, None]
            L.append(f"| {name} | {_pct(test.get(key))} [{_pct(lo)}, {_pct(hi)}] |")
        L += [f"| Label threshold | {test.get('threshold')} |", "", "### Per label", "", "| Label | Precision | Recall | F1 | Rows |", "|---|---:|---:|---:|---:|"]
        L += [f"| {r['label']} | {_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | {r['support']:,} |" for r in test.get("per_class", [])[:60]]
    elif task == "classification":
        L += [f"Results on the **{test_name}** set ({test.get('n', 0):,} rows). Brackets are 95% bootstrap intervals.", "",
              "| Metric | Value |", "|---|---:|",
              f"| Accuracy | {_pct(test.get('accuracy'))} [{_pct((test.get('accuracy_ci') or [None])[0])}, {_pct((test.get('accuracy_ci') or [None, None])[1])}] |",
              f"| Macro F1 | {_pct(test.get('macro_f1'))} [{_pct((test.get('macro_f1_ci') or [None])[0])}, {_pct((test.get('macro_f1_ci') or [None, None])[1])}] |",
              f"| Balanced accuracy | {_pct(test.get('balanced_accuracy'))} |",
              f"| Calibration error (ECE) | {_num((test.get('calibration') or {}).get('ece'))} |"]
        b = test.get("baseline") or {}
        if b:
            L.append(f"| Baseline ({b.get('name')}) macro F1 | {_pct(b.get('macro_f1'))} |")
        ab = test.get("abstention") or {}
        if ab:
            L.append(f"| Answered at confidence ≥ {ab.get('threshold')} | {ab.get('routed', 0):,} of {test.get('n', 0):,} ({ab.get('right', 0):,} right) |")
        L += ["", "### Per label", "", "| Label | Precision | Recall | F1 | Rows |", "|---|---:|---:|---:|---:|"]
        for r in test.get("per_class", [])[:60]:
            L.append(f"| {r['label']} | {_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} | {r['support']:,} |")
        if test.get("confused_pairs"):
            L += ["", "### Most common confusions", ""] + [f"- **{p['true']}** predicted as **{p['pred']}**: {p['count']:,} times" for p in test["confused_pairs"][:6]]
        if test.get("slices"):
            L += ["", "### Slices", "", "| Slice | Rows | Accuracy | Macro F1 |", "|---|---:|---:|---:|"]
            L += [f"| {x['name']} | {x['n']:,} | {_pct(x['accuracy'])} | {_pct(x['macro_f1'])} |" for x in test["slices"][:30]]
    else:
        L += [f"Results on the **{test_name}** set ({test.get('n', 0):,} rows).", "", "| Metric | Value |", "|---|---:|",
              f"| MAE | {_num(test.get('mae'))} [{_num((test.get('mae_ci') or [None])[0])}, {_num((test.get('mae_ci') or [None, None])[1])}] |",
              f"| RMSE | {_num(test.get('rmse'))} |", f"| R² | {_num(test.get('r2'))} |"]
        b = test.get("baseline") or {}
        if b:
            L.append(f"| Baseline ({b.get('name')}) MAE | {_num(b.get('mae'))} |")
    for name, rep in d["extra"].items():
        if rep:
            L += ["", f"### Extra evaluation: {rep.get('dataset_name', name)}", "",
                  f"{rep.get('n', 0):,} rows. " + (f"Accuracy {_pct(rep.get('accuracy'))}, macro F1 {_pct(rep.get('macro_f1'))}." if task != "regression"
                                                   else f"MAE {_num(rep.get('mae'))}, RMSE {_num(rep.get('rmse'))}.")]
    L.append("")
    if gates.get("results"):
        L += ["### Acceptance gates", ""] + [f"- {'✅' if g['passed'] else '❌'} {g['text']}" for g in gates["results"]] + [""]
    g = d["golden"]
    if g:
        L += ["### Golden tests", "", f"{g['passed']} of {g['n']} passed.", ""]
        L += [f"- {'✅' if c['passed'] else '❌'} `{str(c['input'])[:80]}` → expected **{c['expected']}**, got **{c['got']}**" for c in g["cases"][:20]]
        L.append("")
    lat = d["latency"]
    if lat:
        L += ["### Speed", "", "One input at a time, including input preparation:", ""]
        L += [f"- {dev.upper()}: median {v['p50']:.2f} ms, p95 {v['p95']:.2f} ms" for dev, v in lat.items()] + [""]

    ex = d["exports"]
    if ex:
        L += ["## Exported files", "", "| Format | File | Size | Parity with PyTorch |", "|---|---|---:|---|"]
        for fmt, e in ex.items():
            par = e.get("parity") or {}
            ptxt = (f"max diff {par['max_abs_diff']:.1e}, labels agree {_pct(par.get('label_agreement'))}" if par.get("max_abs_diff") is not None else "")
            L.append(f"| {fmt} | `{e.get('file')}` | {e.get('mb', 0):.1f} MB | {ptxt} |")
        L.append("")

    L += ["## Limitations and risks", "", edits.get("limitations") or
          "- Scores come from data shaped like the training data. Inputs that look different (new slang, other languages, longer texts) will score lower.",
          ""]
    if ds and (ds.get("synthetic") or (ds.get("source") or {}).get("kind") in ("synthetic", "draft")):
        L += ["- ⚠️ The model was trained on synthetic data. Check it on real inputs before relying on it.", ""]
    if edits.get("ethics"):
        L += ["## Ethical considerations", "", edits["ethics"], ""]

    L += ["## How to use it", "", "With the exported ONNX file and `predict.py` from the release package:", "", "```bash",
          "pip install onnxruntime numpy" + (" tokenizers" if model.get("template") == "transformer" else ""),
          "python predict.py \"your input here\"", "```", "",
          "Or from MSMF: the `msmf_predict` MCP tool, or `POST /api/runs/{id}/predict` with `{\"inputs\": [\"...\"]}`.", ""]
    if edits.get("authors"):
        L += ["## Authors", "", edits["authors"], ""]
    L += ["---", "_Generated by Mad Scientist's Model Factory from the run's own records._", ""]
    return "\n".join(x for x in L if x is not None)


def write_model_card(run_dir: Path) -> Path:
    text = render(run_dir)
    p = run_dir / "MODEL_CARD.md"
    p.write_text(text, encoding="utf-8")
    return p


def update_card(run_dir: Path, fields: dict) -> Path:
    cur = read_json(run_dir / "card.json", {})
    for k, v in fields.items():
        if k in SECTIONS and v is not None:
            cur[k] = v
    (run_dir / "card.json").write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return write_model_card(run_dir)
