"""Phase 9: SHAP explanations.

Tree models (XGBoost, Random Forest) use the exact TreeExplainer on the scaled features.
SVM and MLP fall back to a permutation explainer over predict_proba with a small background
sample. SHAP values describe how the model uses each feature (association), not causation.
"""
import numpy as np
import pandas as pd
import shap

from config import CLASS_LIST, FEATURES

# id(pipe) -> (pipe, explainer). Keeping the pipeline alive keeps its id from being reused,
# and the identity check means an explainer is only ever used with the model it was built for.
_cache = {}


def _split(pipe):
    """Return (transform-only steps, final classifier). SMOTE is skipped: it only acts in fit."""
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    return scaler, clf


def _explainer(pipe, background=None):
    """``(kind, explainer)`` for a pipeline, built once: exact for trees, permutation otherwise."""
    key = id(pipe)
    hit = _cache.get(key)
    if hit is not None and hit[0] is pipe:
        return hit[1]
    scaler, clf = _split(pipe)
    name = type(clf).__name__
    if name in ("XGBClassifier", "RandomForestClassifier"):
        exp = ("tree", shap.TreeExplainer(clf))
    else:
        if background is None:
            raise ValueError("A background sample is needed for non-tree models.")
        bg = scaler.transform(background[FEATURES].sample(min(100, len(background)), random_state=0))
        exp = ("perm", shap.PermutationExplainer(clf.predict_proba, bg))
    _cache[key] = (pipe, exp)
    return exp


def _values(pipe, X, background=None):
    """SHAP values as array (n_samples, n_features, n_classes) in probability or margin space."""
    scaler, _ = _split(pipe)
    kind, exp = _explainer(pipe, background)
    Xs = scaler.transform(X[FEATURES])
    if kind == "tree":
        sv = exp.shap_values(Xs)
        base = np.atleast_1d(exp.expected_value)
    else:
        e = exp(Xs, max_evals=2 * len(FEATURES) + 1)
        sv, base = e.values, e.base_values[0]
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == len(CLASS_LIST) and sv.shape[2] == len(FEATURES):
        sv = np.transpose(sv, (1, 2, 0))  # old list-of-classes layout
    return sv, np.asarray(base, dtype=float), kind


def explain_one(pipe, row: pd.DataFrame, background=None, top=None):
    """Per-feature contributions for one record, for every class.

    Returns contributions sorted by absolute impact on the predicted class.
    """
    sv, base, kind = _values(pipe, row, background)
    proba = pipe.predict_proba(row[FEATURES])[0]
    pred = int(np.argmax(proba))
    contribs = []
    for j, f in enumerate(FEATURES):
        contribs.append({
            "feature": f,
            "value": float(row.iloc[0][f]),
            "shap": {CLASS_LIST[k]: float(sv[0, j, k]) for k in range(len(CLASS_LIST))},
            "impact": float(sv[0, j, pred]),
        })
    contribs.sort(key=lambda c: -abs(c["impact"]))
    if top:
        contribs = contribs[:top]
    return {
        "explained_class": CLASS_LIST[pred],
        "space": "log-odds (margin)" if kind == "tree" and _is_margin(pipe) else "probability",
        "base_value": {CLASS_LIST[k]: float(base[k]) for k in range(min(len(base), len(CLASS_LIST)))},
        "contributions": contribs,
    }


def _is_margin(pipe):
    """Whether the model's SHAP values are in log-odds (XGBoost) rather than probability."""
    return type(pipe.named_steps["clf"]).__name__ == "XGBClassifier"


def global_importance(pipe, X, background=None, max_rows=400):
    """Mean |SHAP| per feature and class over a sample of records (holdout by default)."""
    Xs = X[FEATURES].sample(min(max_rows, len(X)), random_state=0) if len(X) > max_rows else X[FEATURES]
    sv, _, _kind = _values(pipe, Xs, background if background is not None else X)
    mean_abs = np.abs(sv).mean(axis=0)  # (features, classes)
    rows = []
    for j, f in enumerate(FEATURES):
        rows.append({"feature": f, "overall": float(mean_abs[j].sum()),
                     **{c: float(mean_abs[j, k]) for k, c in enumerate(CLASS_LIST)}})
    rows.sort(key=lambda r: -r["overall"])
    # Beeswarm-style points for the top features (Pathological class), downsampled
    top = [r["feature"] for r in rows[:8]]
    pts = []
    k_path = CLASS_LIST.index("Pathological")
    for f in top:
        j = FEATURES.index(f)
        vals = Xs[f].values
        lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
        for i in range(0, len(Xs), max(1, len(Xs) // 150)):
            pts.append({"feature": f, "shap": float(sv[i, j, k_path]),
                        "norm_value": float(np.clip((vals[i] - lo) / (hi - lo + 1e-12), 0, 1))})
    return {"space": "log-odds (margin)" if _is_margin(pipe) else "probability",
            "n": len(Xs), "features": rows, "pathological_points": pts}
