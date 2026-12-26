"""Phase 6: metrics, calibration and error analysis helpers (used by train.py and the API)."""
from itertools import pairwise

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

from config import CLASS_LIST

LABELS = [0, 1, 2]  # encoded classes: 0 Normal, 1 Suspect, 2 Pathological


def classification_metrics(y_true, y_pred, proba=None):
    """Accuracy, F1, precision/recall overall and per class, and the confusion matrix.

    With ``proba`` it also adds ROC AUC (one-vs-rest), log loss, Brier score and ECE.
    A class absent from ``y_true`` scores 0 instead of raising.
    """
    rep = classification_report(y_true, y_pred, labels=LABELS, target_names=CLASS_LIST,
                                output_dict=True, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=LABELS, zero_division=0),
        "macro_precision": rep["macro avg"]["precision"],
        "macro_recall": rep["macro avg"]["recall"],
        "pathological_recall": rep["Pathological"]["recall"],
        "pathological_precision": rep["Pathological"]["precision"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_class": {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"],
                          "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])}
                      for c in CLASS_LIST},
    }
    if proba is not None:
        out["roc_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                           labels=LABELS)
        out["log_loss"] = log_loss(y_true, proba, labels=LABELS)
        out["brier"] = multiclass_brier(y_true, proba)
        out["ece"] = expected_calibration_error(y_true, proba)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def multiclass_brier(y_true, proba):
    """Mean squared distance between the probabilities and the one-hot truth (0 best, 2 worst)."""
    onehot = np.eye(proba.shape[1])[np.asarray(y_true)]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def reliability_bins(y_true, proba, n_bins=10):
    """Top-label reliability: confidence of the predicted class vs. how often it was right."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            bins.append({"lo": float(lo), "hi": float(hi), "count": int(m.sum()),
                         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return bins


def expected_calibration_error(y_true, proba, n_bins=10):
    """Gap between confidence and accuracy, averaged over the reliability bins by size."""
    n = len(proba)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["confidence"])
                     for b in reliability_bins(y_true, proba, n_bins)))


def error_analysis(ids, X, y_true, y_pred, proba, limit=40):
    """List misclassified holdout records, most confident mistakes first."""
    rows = []
    for i in np.where(np.asarray(y_true) != np.asarray(y_pred))[0]:
        rows.append({
            "id": ids[i],
            "true": CLASS_LIST[int(y_true[i])],
            "predicted": CLASS_LIST[int(y_pred[i])],
            "confidence": float(proba[i].max()),
            "probabilities": [float(p) for p in proba[i]],
            "LB": float(X.iloc[i]["LB"]), "ASTV": float(X.iloc[i]["ASTV"]),
            "ALTV": float(X.iloc[i]["ALTV"]), "DP": float(X.iloc[i]["DP"]),
        })
    rows.sort(key=lambda r: -r["confidence"])
    pairs = {}
    for r in rows:
        key = f"{r['true']} → {r['predicted']}"
        pairs[key] = pairs.get(key, 0) + 1
    return {"count": len(rows), "by_pair": pairs, "records": rows[:limit]}
