import sqlite3

import pytest

from backend import database as db

RESULT = {"predicted_class": "Suspect", "review_priority": "Review", "priority_reason": "test",
          "probabilities": {"Normal": 0.2, "Suspect": 0.7, "Pathological": 0.1}}


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    yield c
    c.close()


def fetch(con, row_id):
    return db.row_to_dict(con.execute("SELECT * FROM assessments WHERE id = ?", (row_id,)).fetchone())


def test_record_id_is_zero_padded():
    assert db.record_id_for(7) == "FG-00007"
    assert db.record_id_for(123456) == "FG-123456"


def test_insert_generates_record_id_and_round_trips(con):
    row_id = db.insert_assessment(con, record_id=None, source="manual", features={"LB": 130.0},
                                  result=RESULT, model_name="m", created_at="2026-01-02T03:04:05+00:00")
    rec = fetch(con, row_id)
    assert rec["record_id"] == db.record_id_for(row_id)
    assert rec["features"] == {"LB": 130.0}
    assert rec["probabilities"] == RESULT["probabilities"]
    assert rec["agrees_with_reference"] is None
    assert "p_normal" not in rec


@pytest.mark.parametrize("reference,agrees", [("Suspect", True), ("Normal", False)])
def test_agreement_with_reference(con, reference, agrees):
    row_id = db.insert_assessment(con, record_id="R1", source="sample", features={}, result=RESULT,
                                  model_name="m", reference_label=reference)
    rec = fetch(con, row_id)
    assert rec["record_id"] == "R1"
    assert rec["agrees_with_reference"] is agrees


def test_schema_rejects_unknown_sources(con):
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_assessment(con, record_id="R", source="upload", features={}, result=RESULT, model_name="m")
