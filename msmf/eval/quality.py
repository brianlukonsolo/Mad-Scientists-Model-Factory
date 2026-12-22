"""Quality checks around a finished model: calibration, baselines, acceptance gates, golden tests and run comparison."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------------------------- calibration
def fit_temperature(logits: np.ndarray, y: np.ndarray, iters: int = 200) -> float:
    """Temperature scaling (Guo et al. 2017): one scalar T that minimises dev NLL of softmax(logits / T)."""
    if len(y) < 20:
        return 1.0
    z = logits.astype(np.float64)
    best_t, best_nll = 1.0, _nll(z, y, 1.0)
    for t in np.exp(np.linspace(np.log(0.05), np.log(20), 120)):
        nll = _nll(z, y, t)
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    lo, hi = best_t / 1.15, best_t * 1.15
    for _ in range(40):  # golden-section refine
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if _nll(z, y, m1) < _nll(z, y, m2):
            hi = m2
        else:
            lo = m1
    t = (lo + hi) / 2
    return float(t if _nll(z, y, t) <= best_nll else best_t)


def _nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    s = z / t
    s = s - s.max(1, keepdims=True)
    logp = s - np.log(np.exp(s).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    s = z / t
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


# ---------------------------------------------------------------------------------------------- baselines
def majority_baseline(y_train: np.ndarray, y: np.ndarray, k: int) -> dict:
    from sklearn.metrics import f1_score

    if len(y) == 0:
        return {}
    major = int(np.bincount(y_train, minlength=k).argmax())
    pred = np.full_like(y, major)
    return {"name": "always the most common training label", "accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=range(k), zero_division=0))}


def mean_baseline(y_train: np.ndarray, y: np.ndarray) -> dict:
    if len(y) == 0:
        return {}
    m = float(np.mean(y_train))
    return {"name": "always the training mean", "mae": float(np.abs(y - m).mean()), "rmse": float(np.sqrt(((y - m) ** 2).mean()))}


# ---------------------------------------------------------------------------------------------- gates
def metric_value(name: str, report: dict | None, latency: dict | None = None, golden: dict | None = None) -> float | None:
    """Resolve metric names such as macro_f1, accuracy, ece, recall:attack, f1:none, latency_cpu_p95_ms, golden_pass_rate."""
    if name == "golden_pass_rate":
        return golden.get("pass_rate") if golden else None
    if name.startswith("latency_"):
        parts = name.split("_")  # latency_cpu_p95_ms
        if len(parts) >= 3 and latency:
            return (latency.get(parts[1]) or {}).get(parts[2])
        return None
    if not report:
        return None
    if ":" in name:
        metric, label = name.split(":", 1)
        for row in report.get("per_class", []):
            if row["label"] == label:
                return row.get(metric)
        return None
    if name == "ece":
        return (report.get("calibration") or {}).get("ece")
    v = report.get(name)
    return float(v) if isinstance(v, (int, float)) else None


def evaluate_gates(gates: list[dict], reports: dict[str, dict], latency: dict | None, golden: dict | None) -> dict:
    results, ok = [], True
    for g in gates:
        v = metric_value(g["metric"], reports.get(g.get("set", "test")), latency, golden)
        if v is None:
            passed = False
            why = f"{g['metric']} is not available for set {g.get('set', 'test')}"
        else:
            passed = v >= g["value"] if g.get("op", ">=") == ">=" else v <= g["value"]
            why = f"{g['metric']} on {g.get('set', 'test')} is {v:.4g} (needs {g.get('op', '>=')} {g['value']})"
        ok &= passed
        results.append({**g, "actual": v, "passed": bool(passed), "text": why})
    return {"passed": bool(ok) if gates else None, "results": results}


# ---------------------------------------------------------------------------------------------- golden tests
def run_golden(cases: list[dict], predict_fn, task: str, tolerance: float = 0.0) -> dict:
    if not cases:
        return {}
    try:
        preds = predict_fn([c["input"] for c in cases])
    except Exception:  # noqa: BLE001 - one bad case must not hide the others, or fail the run
        preds = []
        for c in cases:
            try:
                preds.append(predict_fn([c["input"]])[0])
            except Exception as e:  # noqa: BLE001
                preds.append({"error": str(e)})
    out = []
    for c, p in zip(cases, preds):
        if p.get("error"):
            out.append({"input": c["input"], "expected": c["expected"], "got": None, "passed": False, "note": c.get("note", ""), "error": p["error"]})
        elif task == "multilabel":
            from ..data.io import parse_labels

            out.append({"input": c["input"], "expected": c["expected"], "got": p["labels"], "confidence": p.get("confidence"),
                        "passed": parse_labels(c["expected"]) == p["labels"], "note": c.get("note", "")})
        elif task == "classification":
            got = p["label"]
            passed = str(got) == str(c["expected"])
            out.append({"input": c["input"], "expected": c["expected"], "got": got, "confidence": p.get("confidence"),
                        "passed": passed, "note": c.get("note", "")})
        else:
            got = p["value"]
            tol = float(c.get("tolerance", tolerance) or 0)
            try:
                passed = abs(got - float(c["expected"])) <= tol
            except (TypeError, ValueError):
                passed = False
            out.append({"input": c["input"], "expected": c["expected"], "got": got, "tolerance": tol, "passed": passed,
                        "note": c.get("note", "")})
    n_pass = sum(r["passed"] for r in out)
    return {"n": len(out), "passed": n_pass, "pass_rate": n_pass / len(out), "cases": out}


# ---------------------------------------------------------------------------------------------- comparing two runs
def compare_predictions(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, labels: list[str], draws: int = 5000,
                        seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap on accuracy and macro F1, plus McNemar's exact test on the rows where only one run is right."""
    from scipy import stats
    from sklearn.metrics import f1_score

    n, k = len(y), len(labels)
    a_ok, b_ok = pred_a == y, pred_b == y
    rng = np.random.default_rng(seed)
    d_acc, d_f1 = np.empty(draws), np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        d_acc[i] = b_ok[idx].mean() - a_ok[idx].mean()
        if i < 1000:  # macro F1 is slower; 1,000 draws are plenty
            d_f1[i] = (f1_score(y[idx], pred_b[idx], average="macro", labels=range(k), zero_division=0)
                       - f1_score(y[idx], pred_a[idx], average="macro", labels=range(k), zero_division=0))
    d_f1 = d_f1[:1000]
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = float(stats.binomtest(only_b, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
    f1a = float(f1_score(y, pred_a, average="macro", labels=range(k), zero_division=0))
    f1b = float(f1_score(y, pred_b, average="macro", labels=range(k), zero_division=0))
    lo, hi = np.percentile(d_f1, [2.5, 97.5])
    verdict = ("B is better" if lo > 0 else "A is better" if hi < 0 else "no clear difference")
    return {"n": int(n), "accuracy": {"a": float(a_ok.mean()), "b": float(b_ok.mean()), "diff": float(b_ok.mean() - a_ok.mean()),
                                      "ci95": [float(x) for x in np.percentile(d_acc, [2.5, 97.5])]},
            "macro_f1": {"a": f1a, "b": f1b, "diff": f1b - f1a, "ci95": [float(lo), float(hi)]},
            "mcnemar": {"only_a_right": only_a, "only_b_right": only_b, "p_value": p},
            "verdict": f"{verdict} on macro F1 (95% paired bootstrap interval {lo * 100:+.1f} to {hi * 100:+.1f} points)"}


def compare_multilabel(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, draws: int = 5000, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap on exact-match accuracy and micro F1 for 0/1 label matrices."""
    from scipy import stats

    def micro(p):
        return np.stack([(p & y).sum(1), (p & ~y).sum(1), (~p & y).sum(1)], axis=1).astype(float)  # tp, fp, fn per row

    def f1(c):
        return 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1e-9)

    y, pred_a, pred_b = y.astype(bool), pred_a.astype(bool), pred_b.astype(bool)
    n = len(y)
    a_ok, b_ok = (pred_a == y).all(1), (pred_b == y).all(1)
    ca, cb = micro(pred_a), micro(pred_b)
    rng = np.random.default_rng(seed)
    d_acc, d_f1 = np.empty(draws), np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        d_acc[i] = b_ok[idx].mean() - a_ok[idx].mean()
        d_f1[i] = f1(cb[idx].sum(0)) - f1(ca[idx].sum(0))
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    lo, hi = np.percentile(d_f1, [2.5, 97.5])
    fa, fb = float(f1(ca.sum(0))), float(f1(cb.sum(0)))
    verdict = "B is better" if lo > 0 else "A is better" if hi < 0 else "no clear difference"
    return {"n": n, "accuracy": {"a": float(a_ok.mean()), "b": float(b_ok.mean()), "diff": float(b_ok.mean() - a_ok.mean()),
                                 "ci95": [float(x) for x in np.percentile(d_acc, [2.5, 97.5])]},
            "micro_f1": {"a": fa, "b": fb, "diff": fb - fa, "ci95": [float(lo), float(hi)]},
            "mcnemar": {"only_a_right": only_a, "only_b_right": only_b,
                        "p_value": float(stats.binomtest(only_b, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0},
            "verdict": f"{verdict} on micro F1 (95% paired bootstrap interval {lo * 100:+.1f} to {hi * 100:+.1f} points)"}


def finite(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v
