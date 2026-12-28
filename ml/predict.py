"""Phase 7 helper: load the saved pipeline and classify records.

    python ml/predict.py path/to/records.csv     # prints predictions for a CSV
"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ALL_MODELS, BEST_MODEL, CLASS_LIST, FEATURES, KAGGLE_TO_UCI  # noqa: E402

# Review priority is a teaching rule, not a clinical protocol: anything that is not
# confidently Normal is flagged, and a meaningful Pathological probability is flagged first.
URGENT_PATH_PROB = 0.30
REVIEW_NON_NORMAL_PROB = 0.35


@lru_cache(maxsize=1)
def load_model():
    """The selected, calibrated pipeline from models/best_model.joblib (loaded once)."""
    return joblib.load(BEST_MODEL)


@lru_cache(maxsize=1)
def load_all_models():
    """Every tuned candidate pipeline by name, for the model comparison view (loaded once)."""
    return joblib.load(ALL_MODELS)


def review_priority(proba: np.ndarray) -> tuple[str, str]:
    """Map class probabilities (Normal, Suspect, Pathological) to a review priority and reason."""
    p_norm, p_susp, p_path = proba
    pred = CLASS_LIST[int(np.argmax(proba))]
    if pred == "Pathological" or p_path >= URGENT_PATH_PROB:
        return "Urgent review", f"Pathological probability {p_path:.0%}"
    if pred == "Suspect" or (p_susp + p_path) >= REVIEW_NON_NORMAL_PROB:
        return "Review", f"Non-normal probability {p_susp + p_path:.0%}"
    return "Routine", f"Normal probability {p_norm:.0%}"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept UCI short names (any case) or the Kaggle long names."""
    lower = {c.lower(): c for c in FEATURES}
    ren = {}
    for col in df.columns:
        c = col.strip()
        if c in KAGGLE_TO_UCI:
            ren[col] = KAGGLE_TO_UCI[c]
        elif c.lower() in lower:
            ren[col] = lower[c.lower()]
    return df.rename(columns=ren)


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 21 model features as finite numbers, or raise ValueError naming the bad columns or CSV rows."""
    df = normalize_columns(df)
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(X.to_numpy(dtype=float)).all(axis=1)  # NaN from bad text, or +/-inf
    if bad.any():
        where = np.where(bad)[0]
        rows = ", ".join(str(i + 2) for i in where[:10])  # +2: header + 1-based
        more = f" and {len(where) - 10} more" if len(where) > 10 else ""
        raise ValueError(f"Non-numeric, empty or infinite values in CSV rows {rows}{more}")
    return X


def predict_frame(X: pd.DataFrame, model=None) -> list[dict]:
    """Predict every row: class, per-class probabilities and review priority."""
    model = model or load_model()
    proba = model.predict_proba(X[FEATURES])
    out = []
    for p in proba:
        prio, reason = review_priority(p)
        out.append({"predicted_class": CLASS_LIST[int(np.argmax(p))],
                    "probabilities": {c: float(v) for c, v in zip(CLASS_LIST, p, strict=True)},
                    "review_priority": prio, "priority_reason": reason})
    return out


def predict_one(features: dict, model=None) -> dict:
    """Predict a single record given as a feature dict."""
    return predict_frame(pd.DataFrame([features])[FEATURES], model)[0]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python ml/predict.py records.csv")
    frame = pd.read_csv(sys.argv[1])
    X = validate_frame(frame)
    for i, r in enumerate(predict_frame(X)):
        probs = "  ".join(f"{c[:4]} {v:5.1%}" for c, v in r["probabilities"].items())
        print(f"row {i + 1:4d}  {r['predicted_class']:12s} {probs}  [{r['review_priority']}]")
