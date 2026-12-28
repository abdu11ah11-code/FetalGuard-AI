import io
import json

import numpy as np
import pandas as pd
import pytest

from config import CLASS_LIST, FEATURES, HOLDOUT_CSV, METRICS_JSON
from predict import load_model, predict_frame, review_priority, validate_frame


@pytest.fixture(scope="module")
def holdout():
    return pd.read_csv(HOLDOUT_CSV)


def test_model_beats_majority_baseline():
    with open(METRICS_JSON, encoding="utf-8") as fh:
        m = json.load(fh)
    best = m["holdout"][m["best_model"]]
    assert best["macro_f1"] > m["baseline"]["macro_f1"] + 0.4
    assert best["pathological_recall"] >= 0.8


def test_probabilities_are_valid(holdout):
    proba = load_model().predict_proba(holdout[FEATURES].head(50))
    assert proba.shape == (50, 3)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert (proba >= 0).all()


def test_predict_frame_output(holdout):
    out = predict_frame(holdout[FEATURES].head(3))
    assert len(out) == 3
    for r in out:
        assert r["predicted_class"] in CLASS_LIST
        assert r["review_priority"] in {"Urgent review", "Review", "Routine"}


@pytest.mark.parametrize("proba,expected", [
    ([0.1, 0.1, 0.8], "Urgent review"),
    ([0.6, 0.05, 0.35], "Urgent review"),   # Pathological probability above 30% is escalated
    ([0.2, 0.7, 0.1], "Review"),
    ([0.6, 0.3, 0.1], "Review"),             # 40% non-normal
    ([0.95, 0.04, 0.01], "Routine"),
])
def test_review_priority(proba, expected):
    assert review_priority(np.array(proba))[0] == expected


def test_validate_frame_accepts_kaggle_names(holdout):
    from config import KAGGLE_TO_UCI
    inv = {v: k for k, v in KAGGLE_TO_UCI.items()}
    X = validate_frame(holdout[FEATURES].head(2).rename(columns=inv))
    assert list(X.columns) == FEATURES


def test_validate_frame_reports_missing_columns(holdout):
    with pytest.raises(ValueError, match="LB"):
        validate_frame(holdout[FEATURES].drop(columns=["LB"]))


def test_validate_frame_names_bad_csv_rows(holdout):
    frame = holdout[FEATURES].head(3).astype(object)
    frame.loc[frame.index[1], "ASTV"] = "n/a"
    with pytest.raises(ValueError, match="rows 3$"):  # header is line 1, so data row 2 is line 3
        validate_frame(frame)


@pytest.mark.parametrize("value", ["inf", "-inf", float("inf")])
def test_validate_frame_refuses_infinite_values(holdout, value):
    frame = holdout[FEATURES].head(3).astype(object)
    frame.loc[frame.index[2], "LB"] = value
    with pytest.raises(ValueError, match="infinite values in CSV rows 4$"):
        validate_frame(frame)


def test_validate_frame_matches_names_ignoring_case_and_spaces(holdout):
    frame = holdout[FEATURES].head(1).rename(columns={c: f" {c.lower()} " for c in FEATURES})
    assert list(validate_frame(frame).columns) == FEATURES


# --- API ---------------------------------------------------------------------------

def _body(row, **kw):
    return {"features": {f: float(row[f]) for f in FEATURES}, **kw}


def test_api_predict_saves_and_explains(client, holdout):
    row = holdout[holdout["fetal_health"] == 3].iloc[0]
    r = client.post("/api/predict", json=_body(row, source="sample", record_id=row["record_id"],
                                                reference_label="Pathological"))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["id"] and d["record_id"] == row["record_id"]
    assert abs(sum(d["probabilities"].values()) - 1) < 1e-4
    assert len(d["explanation"]["contributions"]) == 21
    assert set(d["model_comparison"]) == {"SVM", "Random Forest", "XGBoost", "MLP"}
    assert client.get(f"/api/assessments/{d['id']}").status_code == 200
    rep = client.get(f"/api/reports/{d['id']}")
    assert rep.status_code == 200 and "FetalGuard AI assessment report" in rep.text


def test_generated_record_ids_stay_unique_after_delete(client, holdout):
    body = _body(holdout.iloc[0], source="manual")
    first, second = (client.post("/api/predict", json=body).json() for _ in range(2))
    assert client.delete(f"/api/assessments/{first['id']}").status_code in (200, 204)
    third = client.post("/api/predict", json=body).json()
    assert third["record_id"] != second["record_id"]
    assert third["record_id"] == f"FG-{third['id']:05d}"


def test_api_rejects_out_of_range(client, holdout):
    body = _body(holdout.iloc[0])
    body["features"]["LB"] = 999
    assert client.post("/api/predict", json=body).status_code == 422


def test_api_batch_csv(client, holdout):
    csv = holdout.head(12).to_csv(index=False).encode()
    r = client.post("/api/predict/batch", files={"file": ("b.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["count"] == 12 and sum(d["class_counts"].values()) == 12
    assert d["agreement"] is not None
    hist = client.get("/api/assessments", params={"batch_id": d["batch_id"]}).json()
    assert hist["total"] == 12
    exp = client.get("/api/assessments/export.csv", params={"batch_id": d["batch_id"]})
    assert exp.status_code == 200 and exp.text.count("\n") == 13


def test_api_batch_rejects_infinite_values(client, holdout):
    frame = holdout[FEATURES].head(2).astype(object)
    frame.iloc[1, 0] = "inf"
    body = io.BytesIO(frame.to_csv(index=False).encode())
    r = client.post("/api/predict/batch", files={"file": ("b.csv", body, "text/csv")})
    assert r.status_code == 400 and "rows 3" in r.json()["detail"]


def test_api_batch_rejects_bad_csv(client):
    r = client.post("/api/predict/batch", files={"file": ("b.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert r.status_code == 400 and "Missing required columns" in r.json()["detail"]


def test_api_read_endpoints(client):
    for path in ["/api/health", "/api/meta", "/api/overview", "/api/analytics/dataset", "/api/models",
                 "/api/explain/global", "/api/samples", "/api/samples/random?cls=Suspect"]:
        assert client.get(path).status_code == 200, path


def test_validate_frame_says_how_many_bad_rows_were_not_listed(holdout):
    frame = holdout[FEATURES].head(13).astype(object)
    frame["DP"] = "?"
    with pytest.raises(ValueError, match=r"rows 2, 3, .*, 11 and 3 more$"):
        validate_frame(frame)
