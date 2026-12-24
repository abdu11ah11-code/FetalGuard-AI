"""Metadata, overview stats, CTG analytics, model metrics, SHAP summary and held-out samples."""

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from backend import database as db
from backend import services as svc

router = APIRouter(prefix="/api", tags=["analytics"])


@router.get("/health")
def health():
    """Liveness check with the name of the serving model."""
    return {"status": "ok", "model": svc.model_name()}


@router.get("/meta")
def meta():
    """Classes, disclaimer, training time and every CTG feature with its name, unit and range."""
    m = svc.metrics()
    stats = m["feature_stats"]
    return {
        "model": m["best_model"], "classes": svc.CLASS_LIST, "disclaimer": svc.DISCLAIMER,
        "trained_at": m["created_at"],
        "features": [{"key": f, "name": svc.FEATURE_INFO[f][0], "unit": svc.FEATURE_INFO[f][1],
                      "group": svc.FEATURE_INFO[f][2], **stats[f]} for f in svc.FEATURES],
    }


@router.get("/overview")
def overview():
    """Dashboard summary: saved assessment counts, dataset class balance, model scores and recent records."""
    ds = svc.dataset()
    with db.connect() as con:
        total = con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        by_class = dict(con.execute(
            "SELECT predicted_class, COUNT(*) FROM assessments GROUP BY predicted_class").fetchall())
        by_priority = dict(con.execute(
            "SELECT review_priority, COUNT(*) FROM assessments GROUP BY review_priority").fetchall())
        by_day = [dict(r) for r in con.execute(
            """SELECT substr(created_at,1,10) AS day,
                      SUM(predicted_class='Normal') AS Normal,
                      SUM(predicted_class='Suspect') AS Suspect,
                      SUM(predicted_class='Pathological') AS Pathological
               FROM assessments GROUP BY day ORDER BY day DESC LIMIT 14""").fetchall()][::-1]
        ref = con.execute("""SELECT COUNT(*), SUM(reference_label = predicted_class)
                             FROM assessments WHERE reference_label IS NOT NULL""").fetchone()
        recent = [db.row_to_dict(r) for r in con.execute(
            "SELECT * FROM assessments ORDER BY id DESC LIMIT 8").fetchall()]
        flagged = [db.row_to_dict(r) for r in con.execute(
            """SELECT * FROM assessments WHERE predicted_class != 'Normal'
               ORDER BY CASE review_priority WHEN 'Urgent review' THEN 0 ELSE 1 END, id DESC LIMIT 6""").fetchall()]
    m = svc.metrics()
    return {
        "assessments": {
            "total": total,
            "by_class": {c: int(by_class.get(c, 0)) for c in svc.CLASS_LIST},
            "by_priority": {p: int(by_priority.get(p, 0)) for p in ("Urgent review", "Review", "Routine")},
            "flagged": int(by_class.get("Suspect", 0) + by_class.get("Pathological", 0)),
            "by_day": by_day,
            "reference_checked": int(ref[0] or 0),
            "reference_agreement": (ref[1] / ref[0]) if ref[0] else None,
        },
        "dataset": {
            "total": len(ds),
            "raw_total": 2126,
            "by_class": {c: int((ds["label"] == c).sum()) for c in svc.CLASS_LIST},
        },
        "model": {"name": m["best_model"], **{k: m["holdout"][m["best_model"]][k] for k in
                  ("accuracy", "macro_f1", "pathological_recall", "pathological_precision")}},
        "recent": recent,
        "flagged": flagged,
    }


@router.get("/analytics/dataset")
def dataset_analytics(bins: int = Query(24, ge=8, le=60)):
    """Per-feature histograms and class statistics of the training dataset, plus a scatter sample."""
    ds = svc.dataset()
    out = {"features": {}, "class_counts": {c: int((ds["label"] == c).sum()) for c in svc.CLASS_LIST}}
    for f in svc.FEATURES:
        col = ds[f]
        if col.nunique() <= 12:
            edges = np.unique(col.values)
            edges = np.append(edges, edges[-1] + 1e-9)
            discrete = True
        else:
            edges = np.linspace(col.min(), col.max(), bins + 1)
            discrete = False
        hist = []
        counts = {c: np.histogram(ds.loc[ds["label"] == c, f], bins=edges)[0] for c in svc.CLASS_LIST}
        for i in range(len(edges) - 1):
            hist.append({"x0": float(edges[i]), "x1": float(edges[i + 1]),
                         **{c: int(counts[c][i]) for c in svc.CLASS_LIST}})
        per_class = {}
        for c in svc.CLASS_LIST:
            v = ds.loc[ds["label"] == c, f]
            per_class[c] = {"mean": float(v.mean()), "median": float(v.median()), "std": float(v.std()),
                            "q1": float(v.quantile(.25)), "q3": float(v.quantile(.75)),
                            "min": float(v.min()), "max": float(v.max()),
                            "p05": float(v.quantile(.05)), "p95": float(v.quantile(.95))}
        out["features"][f] = {"name": svc.FEATURE_INFO[f][0], "unit": svc.FEATURE_INFO[f][1],
                              "group": svc.FEATURE_INFO[f][2], "discrete": discrete,
                              "histogram": hist, "per_class": per_class,
                              "corr_with_label": float(np.corrcoef(col, ds["fetal_health"])[0, 1])}
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=min(700, len(ds)), replace=False)
    out["scatter"] = [{"LB": float(ds.iloc[i]["LB"]), "ASTV": float(ds.iloc[i]["ASTV"]),
                       "ALTV": float(ds.iloc[i]["ALTV"]), "MSTV": float(ds.iloc[i]["MSTV"]),
                       "label": ds.iloc[i]["label"]} for i in idx]
    return out


@router.get("/models")
def models():
    """Saved training metrics without the SHAP summary and feature statistics."""
    m = dict(svc.metrics())
    m.pop("shap_global", None)
    m.pop("feature_stats", None)
    return m


@router.get("/explain/global")
def explain_global():
    """Global SHAP importance saved at training time; 404 if it is missing."""
    g = svc.metrics().get("shap_global")
    if not g:
        raise HTTPException(404, "Global SHAP summary missing. Re-run ml/train.py.")
    return {"model": svc.model_name(), **g}


SAMPLE_COLS = ["record_id", "label", "LB", "ASTV", "ALTV", "AC", "DP"]


@router.get("/samples")
def samples(cls: str | None = None, limit: int = Query(60, ge=1, le=500)):
    """Held-out test records, optionally of one class, with a few key features each."""
    df = svc.holdout()
    if cls:
        df = df[df["label"] == cls]
    return {"total": len(df), "items": df[SAMPLE_COLS].head(limit).to_dict(orient="records")}


@router.get("/samples/random")
def random_sample(cls: str | None = None):
    """One random held-out record, optionally of one class; 404 if none match."""
    df = svc.holdout()
    if cls:
        df = df[df["label"] == cls]
    if df.empty:
        raise HTTPException(404, f"No held-out records of class {cls}.")
    r = df.sample(1).iloc[0]
    return _sample(r)


@router.get("/samples/{record_id}")
def sample(record_id: str):
    """One held-out record by ID with all its features and its reference label."""
    df = svc.holdout()
    hit = df[df["record_id"] == record_id]
    if hit.empty:
        raise HTTPException(404, f"Held-out record {record_id} not found.")
    return _sample(hit.iloc[0])


def _sample(r):
    """API shape of a held-out row: ID, reference label and the model features."""
    return {"record_id": r["record_id"], "reference_label": r["label"],
            "features": {f: float(r[f]) for f in svc.FEATURES}}
