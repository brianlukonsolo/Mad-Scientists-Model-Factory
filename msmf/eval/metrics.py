"""Evaluation reports for classification and regression."""

from __future__ import annotations

import warnings
from itertools import pairwise

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

BOOTSTRAP = 200
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def _ci(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def classification_report(y: np.ndarray, probs: np.ndarray, labels: list[str], slices: np.ndarray | None,
                          texts: list[str] | None, threshold: float, seed: int = 0) -> dict:
    k = len(labels)
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = pred == y
    n = len(y)
    out: dict = {"task": "classification", "n": int(n), "labels": labels}
    out["accuracy"] = float(correct.mean())
    out["correct"] = int(correct.sum())
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred)) if n else 0.0
    out["macro_f1"] = float(f1_score(y, pred, average="macro", labels=range(k), zero_division=0))
    out["micro_f1"] = float(f1_score(y, pred, average="micro", labels=range(k), zero_division=0))
    out["weighted_f1"] = float(f1_score(y, pred, average="weighted", labels=range(k), zero_division=0))
    try:
        out["log_loss"] = float(log_loss(y, np.clip(probs, 1e-7, 1), labels=list(range(k))))
    except ValueError:
        out["log_loss"] = None
    if k > 3:
        top3 = np.argsort(-probs, axis=1)[:, :3]
        out["top3_accuracy"] = float((top3 == y[:, None]).any(1).mean())

    # Bootstrap confidence intervals.
    rng = np.random.default_rng(seed)
    accs, f1s = np.empty(BOOTSTRAP), np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        accs[b] = correct[idx].mean()
        f1s[b] = f1_score(y[idx], pred[idx], average="macro", labels=range(k), zero_division=0)
    out["accuracy_ci"], out["macro_f1_ci"] = _ci(accs), _ci(f1s)

    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(k), average=None, zero_division=0)
    out["per_class"] = [{"label": labels[i], "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i in range(k)]
    cm = confusion_matrix(y, pred, labels=range(k))
    out["confusion"] = cm.tolist()
    pairs = [(int(cm[i, j]), labels[i], labels[j]) for i in range(k) for j in range(k) if i != j and cm[i, j]]
    pairs.sort(reverse=True)
    out["confused_pairs"] = [{"true": t, "pred": pr, "count": c} for c, t, pr in pairs[:10]]

    # Calibration.
    bins = np.linspace(0, 1, 11)
    rel, ece = [], 0.0
    for lo, hi in pairwise(bins):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc_b, conf_b = float(correct[m].mean()), float(conf[m].mean())
            ece += m.mean() * abs(acc_b - conf_b)
            rel.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "accuracy": acc_b, "confidence": conf_b})
    out["calibration"] = {"ece": float(ece), "bins": rel}

    # Abstention: answer only when confident, ask for clarification otherwise.
    curve = []
    for t in np.round(np.linspace(0, 0.95, 20), 3):
        m = conf >= t
        curve.append({"threshold": float(t), "coverage": float(m.mean()), "accuracy": float(correct[m].mean()) if m.any() else None})
    m = conf >= threshold
    out["abstention"] = {"threshold": threshold, "routed": int(m.sum()), "right": int(correct[m].sum()),
                         "clarified": int((~m).sum()), "curve": curve}

    if slices is not None:
        sl = []
        for v in sorted(set(slices.tolist())):
            m = slices == v
            sl.append({"name": str(v), "n": int(m.sum()), "correct": int(correct[m].sum()), "accuracy": float(correct[m].mean()),
                       "macro_f1": float(f1_score(y[m], pred[m], average="macro", labels=range(k), zero_division=0))})
        out["slices"] = sl

    wrong = np.where(~correct)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:30]
    out["mistakes"] = [{"index": int(i), "text": (texts[i][:400] if texts else None), "true": labels[y[i]], "pred": labels[pred[i]],
                        "confidence": float(conf[i]), "slice": (str(slices[i]) if slices is not None else None)} for i in wrong]
    return out


def regression_report(y: np.ndarray, pred: np.ndarray, slices: np.ndarray | None, texts: list[str] | None, seed: int = 0) -> dict:
    n = len(y)
    err = pred - y
    out: dict = {"task": "regression", "n": int(n)}
    out["mae"] = float(mean_absolute_error(y, pred))
    out["rmse"] = float(np.sqrt(mean_squared_error(y, pred)))
    out["r2"] = float(r2_score(y, pred)) if n > 1 else None
    rng = np.random.default_rng(seed)
    maes = np.array([np.abs(err[rng.integers(0, n, n)]).mean() for _ in range(BOOTSTRAP)])
    out["mae_ci"] = _ci(maes)
    hist, edges = np.histogram(err, bins=24)
    out["residuals"] = {"counts": hist.tolist(), "edges": edges.tolist()}
    idx = rng.choice(n, size=min(n, 600), replace=False)
    out["scatter"] = [[float(y[i]), float(pred[i])] for i in idx]
    if slices is not None:
        out["slices"] = [{"name": str(v), "n": int((slices == v).sum()), "mae": float(np.abs(err[slices == v]).mean())}
                         for v in sorted(set(slices.tolist()))]
    worst = np.argsort(-np.abs(err))[:30]
    out["mistakes"] = [{"index": int(i), "text": (texts[i][:400] if texts else None), "true": float(y[i]), "pred": float(pred[i]),
                        "error": float(err[i])} for i in worst]
    return out


def latency(samples_ms: list[float]) -> dict:
    a = np.asarray(samples_ms)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "n": len(a)}
