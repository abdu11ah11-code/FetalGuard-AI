"""Export everything the dashboard needs into frontend/demo/demo-data.json, so a static
build (npm run build:demo) can run without the API, e.g. as an online preview.

    python -m backend.export_static

Predictions are precomputed for the 423 held-out records only; a static build cannot
score new values, so manual entry of other values needs the local API.
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend import services as svc
from backend.main import app

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "demo" / "demo-data.json"


def main():
    """Fetch every dashboard response from the in-process API and write demo-data.json."""
    with TestClient(app) as c:
        get = lambda p: c.get(p).json()  # noqa: E731
        data = {
            "meta": get("/api/meta"),
            "dataset": get("/api/analytics/dataset"),
            "models": get("/api/models"),
            "globalShap": get("/api/explain/global"),
            "samples": get("/api/samples?limit=500")["items"],
            "predictions": {},
        }
        h = svc.holdout()
        for _, r in h.iterrows():
            body = {"features": {f: float(r[f]) for f in svc.FEATURES}, "source": "sample",
                    "record_id": r["record_id"], "reference_label": r["label"], "save": False}
            d = c.post("/api/predict", json=body).json()
            for k in ("id", "created_at", "record_id", "source", "batch_id", "notes", "reference_label",
                      "agrees_with_reference"):
                d.pop(k, None)
            for ctb in d["explanation"]["contributions"]:
                ctb["shap"] = {k: round(v, 4) for k, v in ctb["shap"].items()}
                ctb["impact"] = round(ctb["impact"], 4)
            d["model_comparison"] = {m: {k: round(v, 4) for k, v in p.items()} for m, p in d["model_comparison"].items()}
            data["predictions"][r["record_id"]] = {"reference_label": r["label"], **d}
        batch = ROOT / "frontend" / "public" / "sample_batch.csv"
        data["sampleBatchCsv"] = batch.read_text()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(data['predictions'])} predictions)")


if __name__ == "__main__":
    main()
