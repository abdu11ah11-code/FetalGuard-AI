"""Prediction endpoints: single record (with SHAP) and CSV batch."""
import io
import uuid

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend import database as db
from backend import services as svc
from backend.schemas import AssessmentDetail, BatchResult, PredictRequest

router = APIRouter(prefix="/api", tags=["prediction"])

MAX_BATCH_ROWS = 5000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
LABEL_ALIASES = {"1": "Normal", "2": "Suspect", "3": "Pathological", "1.0": "Normal",
                 "2.0": "Suspect", "3.0": "Pathological", "normal": "Normal",
                 "suspect": "Suspect", "pathological": "Pathological"}


@router.post("/predict", response_model=AssessmentDetail)
def predict(req: PredictRequest):
    """Score one record, explain it and, unless ``save`` is false, store it in the history."""
    features = req.features.model_dump()
    result, explanation, comparison = svc.predict_with_explanation(features)
    record = {
        "id": None, "record_id": req.record_id or "unsaved", "created_at": db.now_iso(),
        "source": req.source, "batch_id": None, "features": features,
        **result, "reference_label": req.reference_label, "model_name": svc.model_name(),
        "notes": req.notes,
        "agrees_with_reference": (None if not req.reference_label
                                  else req.reference_label == result["predicted_class"]),
    }
    if req.save:
        with db.connect() as con:
            new_id = db.insert_assessment(
                con, record_id=req.record_id, source=req.source, features=features,
                result=result, model_name=svc.model_name(), reference_label=req.reference_label,
                notes=req.notes, created_at=record["created_at"])
            row = con.execute("SELECT * FROM assessments WHERE id = ?", (new_id,)).fetchone()
            record = db.row_to_dict(row)
    return {**record, "explanation": explanation, "model_comparison": comparison}


def _label(v):
    """Map a reference label given as 1/2/3 or a class name to the class name, else None."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return LABEL_ALIASES.get(str(v).strip().lower()) or LABEL_ALIASES.get(str(v).strip())


@router.post("/predict/batch", response_model=BatchResult)
async def predict_batch(file: UploadFile = File(...), save: bool = True):
    """Score every row of an uploaded CSV (at most 5 MB) and, unless ``save`` is false, store them as one batch."""
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, "Could not read the file as CSV.") from exc
    if frame.empty:
        raise HTTPException(400, "The CSV has no rows.")
    if len(frame) > MAX_BATCH_ROWS:
        raise HTTPException(400, f"The CSV has {len(frame)} rows; the limit is {MAX_BATCH_ROWS}.")
    try:
        X = svc.validate_frame(frame)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    lower = {c.lower(): c for c in frame.columns}
    id_col = lower.get("record_id") or lower.get("id")
    ref_col = lower.get("fetal_health") or lower.get("nsp") or lower.get("reference_label")
    # Read the IDs again as text: as numbers, "007" would lose its zeros and one blank
    # cell would turn every other ID into a float ("101.0").
    ids = pd.read_csv(io.BytesIO(raw), usecols=[id_col], dtype=str)[id_col] if id_col else None
    results = svc.predict_frame(X)
    batch_id = "B-" + uuid.uuid4().hex[:8].upper()
    rows, counts, agree, n_ref = [], {c: 0 for c in svc.CLASS_LIST}, 0, 0
    with db.connect() as con:
        for i, res in enumerate(results):
            given = ids.iloc[i] if ids is not None else None
            # A blank ID cell is read as NaN; give that row a generated ID, not "nan".
            rid = str(given).strip() if given is not None and not pd.isna(given) else ""
            rid = rid or f"{batch_id}-{i + 1:04d}"
            ref = _label(frame.iloc[i][ref_col]) if ref_col else None
            new_id = None
            if save:
                new_id = db.insert_assessment(
                    con, record_id=rid, source="csv", features=X.iloc[i].to_dict(), result=res,
                    model_name=svc.model_name(), reference_label=ref, batch_id=batch_id)
            counts[res["predicted_class"]] += 1
            if ref:
                n_ref += 1
                agree += ref == res["predicted_class"]
            rows.append({"row": i + 1, "id": new_id, "record_id": rid,
                         "predicted_class": res["predicted_class"],
                         "probabilities": res["probabilities"],
                         "review_priority": res["review_priority"], "reference_label": ref})
    return {"batch_id": batch_id, "filename": file.filename or "upload.csv", "count": len(rows),
            "class_counts": counts, "flagged": counts["Suspect"] + counts["Pathological"],
            "agreement": (agree / n_ref) if n_ref else None, "rows": rows}
