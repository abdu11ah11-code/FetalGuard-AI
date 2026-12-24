"""Assessment history, CSV export and printable educational reports."""
import csv
import html
import io

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse

from backend import database as db
from backend import services as svc
from backend.schemas import AssessmentDetail, AssessmentPage

router = APIRouter(prefix="/api", tags=["history"])


def _filters(predicted_class, priority, source, q, date_from, date_to, flagged, batch_id):
    """WHERE clause and arguments shared by the history list and its CSV export."""
    return db.build_filters(predicted_class, priority, source, q, date_from, date_to, flagged, batch_id)


@router.get("/assessments", response_model=AssessmentPage)
def list_assessments(predicted_class: str | None = None, priority: str | None = None,
                     source: str | None = None, q: str | None = None,
                     date_from: str | None = None, date_to: str | None = None,
                     flagged: bool | None = None, batch_id: str | None = None,
                     limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    """One page of saved assessments, newest first, with the total matching the filters."""
    where, args = _filters(predicted_class, priority, source, q, date_from, date_to, flagged, batch_id)
    with db.connect() as con:
        total = con.execute(f"SELECT COUNT(*) FROM assessments {where}", args).fetchone()[0]
        rows = con.execute(f"SELECT * FROM assessments {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                           args + [limit, offset]).fetchall()
    return {"total": total, "items": [db.row_to_dict(r) for r in rows]}


@router.get("/assessments/export.csv")
def export_csv(predicted_class: str | None = None, priority: str | None = None,
               source: str | None = None, q: str | None = None,
               date_from: str | None = None, date_to: str | None = None,
               flagged: bool | None = None, batch_id: str | None = None):
    """Every assessment matching the filters as a CSV download, oldest first."""
    where, args = _filters(predicted_class, priority, source, q, date_from, date_to, flagged, batch_id)
    with db.connect() as con:
        rows = [db.row_to_dict(r) for r in
                con.execute(f"SELECT * FROM assessments {where} ORDER BY id", args).fetchall()]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["record_id", "created_at", "source", "batch_id", "predicted_class", "p_normal",
                "p_suspect", "p_pathological", "review_priority", "reference_label",
                "agrees_with_reference", "model_name", *svc.FEATURES])
    for r in rows:
        p = r["probabilities"]
        w.writerow([r["record_id"], r["created_at"], r["source"], r["batch_id"] or "",
                    r["predicted_class"], f"{p['Normal']:.4f}", f"{p['Suspect']:.4f}",
                    f"{p['Pathological']:.4f}", r["review_priority"], r["reference_label"] or "",
                    "" if r["agrees_with_reference"] is None else r["agrees_with_reference"],
                    r["model_name"], *[r["features"][f] for f in svc.FEATURES]])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=fetalguard_assessments.csv"})


def _get(assessment_id: int) -> dict:
    """Load one saved assessment or raise 404."""
    with db.connect() as con:
        row = con.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"Assessment {assessment_id} not found.")
    return db.row_to_dict(row)


@router.get("/assessments/{assessment_id}", response_model=AssessmentDetail)
def get_assessment(assessment_id: int):
    """One saved assessment with a fresh SHAP explanation and all four models' probabilities."""
    rec = _get(assessment_id)
    _, explanation, comparison = svc.predict_with_explanation(rec["features"])
    return {**rec, "explanation": explanation, "model_comparison": comparison}


@router.delete("/assessments/{assessment_id}", status_code=204)
def delete_assessment(assessment_id: int):
    """Delete one saved assessment; 404 if it does not exist."""
    _get(assessment_id)
    with db.connect() as con:
        con.execute("DELETE FROM assessments WHERE id = ?", (assessment_id,))


STATUS_COLOR = {"Normal": "#0a7d1d", "Suspect": "#8a5a00", "Pathological": "#b3261e"}


@router.get("/reports/{assessment_id}", response_class=HTMLResponse)
def report(assessment_id: int):
    """A self-contained, printable educational report for one assessment."""
    rec = _get(assessment_id)
    _, exp, comparison = svc.predict_with_explanation(rec["features"])
    e = html.escape
    probs = "".join(
        f"<tr><td>{c}</td><td class='bar'><span style='width:{v * 100:.1f}%;background:{STATUS_COLOR[c]}'></span></td>"
        f"<td class='num'>{v:.1%}</td></tr>" for c, v in rec["probabilities"].items())
    contrib = "".join(
        f"<tr><td>{e(c['feature'])}</td><td>{e(svc.FEATURE_INFO[c['feature']][0])}</td>"
        f"<td class='num'>{c['value']:g}</td><td class='num {'up' if c['impact'] > 0 else 'down'}'>"
        f"{c['impact']:+.3f}</td></tr>" for c in exp["contributions"][:8])
    groups = {}
    for f in svc.FEATURES:
        name, unit, group = svc.FEATURE_INFO[f]
        groups.setdefault(group, []).append(
            f"<tr><td>{f}</td><td>{e(name)}</td><td class='num'>{rec['features'][f]:g}</td><td>{e(unit)}</td></tr>")
    feats = "".join(f"<tr class='grp'><td colspan='4'>{e(g)}</td></tr>{''.join(rows)}"
                    for g, rows in groups.items())
    models = "".join(
        f"<tr><td>{e(n)}{' (selected)' if n == rec['model_name'] else ''}</td>"
        + "".join(f"<td class='num'>{p[c]:.1%}</td>" for c in svc.CLASS_LIST) + "</tr>"
        for n, p in comparison.items())
    ref = rec["reference_label"]
    ref_line = (f"Expert reference label: <b>{ref}</b> "
                f"({'agrees with' if rec['agrees_with_reference'] else 'differs from'} the model)") if ref else \
        "No expert reference label was supplied."
    m = svc.metrics()["holdout"][rec["model_name"]]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>FetalGuard AI report {e(rec['record_id'])}</title>
<style>
 body{{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#12302e;max-width:820px;margin:32px auto;padding:0 24px}}
 h1{{font-size:22px;margin:0}} h2{{font-size:15px;margin:28px 0 8px;color:#0f5f59;border-bottom:1px solid #d6e6e4;padding-bottom:4px}}
 .meta{{color:#4a6260}} .status{{display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;font-weight:600;background:{STATUS_COLOR[rec['predicted_class']]}}}
 table{{border-collapse:collapse;width:100%}} td,th{{padding:4px 8px;border-bottom:1px solid #edf3f2;text-align:left}}
 .num{{text-align:right;font-variant-numeric:tabular-nums}} .bar{{width:55%}} .bar span{{display:block;height:10px;border-radius:0 4px 4px 0}}
 .grp td{{font-weight:600;background:#f2f8f7}} .up{{color:#b3261e}} .down{{color:#0f5f59}}
 .note{{background:#fff8e6;border-left:4px solid #f2a600;padding:10px 14px;margin-top:24px}}
 @media print{{body{{margin:0}} .noprint{{display:none}}}}
</style></head><body>
<p class="noprint"><button onclick="print()">Print or save as PDF</button></p>
<h1>FetalGuard AI assessment report</h1>
<p class="meta">Record {e(rec['record_id'])} &nbsp;|&nbsp; {e(rec['created_at'][:19].replace('T', ' '))} UTC &nbsp;|&nbsp; source: {e(rec['source'])} &nbsp;|&nbsp; model: {e(rec['model_name'])}</p>
<h2>Result</h2>
<p>Predicted class <span class="status">{rec['predicted_class']}</span> &nbsp; Review priority: <b>{e(rec['review_priority'])}</b> ({e(rec['priority_reason'])})</p>
<p>{ref_line}</p>
<table>{probs}</table>
<h2>Why the model leaned this way (SHAP, {e(exp['space'])})</h2>
<p class="meta">Positive values pushed the record towards <b>{exp['explained_class']}</b>; negative values pushed it away. These are associations learned from data, not causes.</p>
<table><tr><th>Feature</th><th>Meaning</th><th class="num">Value</th><th class="num">Contribution</th></tr>{contrib}</table>
<h2>All four models</h2>
<table><tr><th>Model</th>{''.join(f'<th class="num">{c}</th>' for c in svc.CLASS_LIST)}</tr>{models}</table>
<h2>CTG measurements</h2>
<table>{feats}</table>
<h2>Model performance on the held-out test set</h2>
<p>Accuracy {m['accuracy']:.1%}, macro-F1 {m['macro_f1']:.3f}, Pathological recall {m['pathological_recall']:.1%}, Pathological precision {m['pathological_precision']:.1%}.</p>
<div class="note"><b>Educational use only.</b> {e(svc.DISCLAIMER)}</div>
</body></html>"""
    return HTMLResponse(page)
