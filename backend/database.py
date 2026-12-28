"""SQLite storage for assessment history (standard-library sqlite3, no ORM needed)."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

DB_PATH = Path(os.environ.get("FETALGUARD_DB", Path(__file__).resolve().parent / "fetalguard.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id       TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    source          TEXT    NOT NULL CHECK (source IN ('manual', 'sample', 'csv')),
    batch_id        TEXT,
    features        TEXT    NOT NULL,
    predicted_class TEXT    NOT NULL,
    p_normal        REAL    NOT NULL,
    p_suspect       REAL    NOT NULL,
    p_pathological  REAL    NOT NULL,
    review_priority TEXT    NOT NULL,
    priority_reason TEXT    NOT NULL,
    reference_label TEXT,
    model_name      TEXT    NOT NULL,
    notes           TEXT
);
CREATE INDEX IF NOT EXISTS ix_assess_created ON assessments (created_at);
CREATE INDEX IF NOT EXISTS ix_assess_class ON assessments (predicted_class);
"""


@contextmanager
def connect():
    """Open the history database; commit if the block succeeds, always close."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    """Create the assessments table and indexes if they are missing."""
    with connect() as con:
        con.executescript(SCHEMA)


def now_iso():
    """Current UTC time as an ISO 8601 string, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def row_to_dict(r: sqlite3.Row) -> dict:
    """Turn a stored row into the API shape: parsed features, a probabilities dict and agreement."""
    d = dict(r)
    d["features"] = json.loads(d["features"])
    d["probabilities"] = {"Normal": d.pop("p_normal"), "Suspect": d.pop("p_suspect"),
                          "Pathological": d.pop("p_pathological")}
    d["agrees_with_reference"] = (None if not d["reference_label"]
                                  else d["reference_label"] == d["predicted_class"])
    return d


def record_id_for(row_id: int) -> str:
    """Generated IDs come from the AUTOINCREMENT primary key, which SQLite never reuses,
    so an ID stays unique even after earlier assessments are deleted."""
    return f"FG-{row_id:05d}"


def insert_assessment(con, *, record_id, source, features, result, model_name,
                      reference_label=None, batch_id=None, notes=None, created_at=None) -> int:
    """Insert one assessment and return its row id. An empty `record_id` gets a generated one."""
    p = result["probabilities"]
    cur = con.execute(
        """INSERT INTO assessments (record_id, created_at, source, batch_id, features,
               predicted_class, p_normal, p_suspect, p_pathological, review_priority,
               priority_reason, reference_label, model_name, notes)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (record_id or "", created_at or now_iso(), source, batch_id,
         json.dumps(features), result["predicted_class"], p["Normal"], p["Suspect"],
         p["Pathological"], result["review_priority"], result["priority_reason"],
         reference_label, model_name, notes))
    if not record_id:  # the row id is only known after the insert
        con.execute("UPDATE assessments SET record_id = ? WHERE id = ?",
                    (record_id_for(cur.lastrowid), cur.lastrowid))
    return cur.lastrowid


def build_filters(predicted_class=None, priority=None, source=None, q=None,
                  date_from=None, date_to=None, flagged=None, batch_id=None):
    """Build a parameterised WHERE clause and its arguments from the history filters.

    ``flagged`` is a switch, as in the static preview: True keeps only Suspect and
    Pathological predictions; False or None leave the class unfiltered.
    """
    where, args = [], []
    if predicted_class:
        where.append("predicted_class = ?")
        args.append(predicted_class)
    if priority:
        where.append("review_priority = ?")
        args.append(priority)
    if source:
        where.append("source = ?")
        args.append(source)
    if batch_id:
        where.append("batch_id = ?")
        args.append(batch_id)
    if flagged is True:
        where.append("predicted_class != 'Normal'")
    if q:
        # Escape LIKE's wildcards so a search for "A_1" or "50%" matches that text only.
        text = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("(record_id LIKE ? ESCAPE '\\' OR notes LIKE ? ESCAPE '\\')")
        args += [f"%{text}%", f"%{text}%"]
    if date_from:
        where.append("created_at >= ?")
        args.append(date_from)
    if date_to:
        where.append("created_at <= ?")
        # A bare date covers the whole day. Stored times carry "+00:00", so
        # "...T23:59:59+00:00" sorts after "...T23:59:59"; "T24:00:00" (ISO 8601
        # end of day) sorts after every time that day and before the next day.
        args.append(date_to + "T24:00:00" if len(date_to) == 10 else date_to)
    return ("WHERE " + " AND ".join(where)) if where else "", args
