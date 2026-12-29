"""Fill the history with demo assessments so the dashboard has something to show.

    python -m backend.seed_demo            (adds 30 held-out samples + one 40-row CSV batch)
    python -m backend.seed_demo --reset    (deletes existing history first)

Uses the API in-process, so the server does not need to be running.
"""
import argparse
from pathlib import Path

from fastapi.testclient import TestClient

from backend import database as db
from backend import services as svc
from backend.main import app

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Add 30 held-out samples (18 normal, 7 suspect, 5 pathological) and the sample CSV batch."""
    ap = argparse.ArgumentParser(description="Fill the history with demo assessments.")
    ap.add_argument("--reset", action="store_true", help="delete the existing history first")
    args = ap.parse_args()
    db.init_db()
    if args.reset:
        with db.connect() as con:
            con.execute("DELETE FROM assessments")
            con.execute("DELETE FROM sqlite_sequence WHERE name='assessments'")
    h = svc.holdout()
    picks = (h[h["label"] == "Normal"].sample(18, random_state=3), h[h["label"] == "Suspect"].sample(7, random_state=3),
             h[h["label"] == "Pathological"].sample(5, random_state=3))
    with TestClient(app) as client:
        n = 0
        for part in picks:
            for _, r in part.iterrows():
                body = {"features": {f: float(r[f]) for f in svc.FEATURES}, "source": "sample",
                        "record_id": r["record_id"], "reference_label": r["label"]}
                client.post("/api/predict", json=body).raise_for_status()
                n += 1
        csv = ROOT / "frontend" / "public" / "sample_batch.csv"
        if csv.exists():
            with open(csv, "rb") as f:
                res = client.post("/api/predict/batch", files={"file": ("sample_batch.csv", f, "text/csv")})
                res.raise_for_status()
                n += res.json()["count"]
    print(f"Added {n} demo assessments to {db.DB_PATH}")


if __name__ == "__main__":
    main()
