"""Loads the trained artefacts once and exposes them to the routes."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from config import CLASS_LIST, CLASS_NAMES, FEATURE_INFO, FEATURES, HOLDOUT_CSV, METRICS_JSON, PROCESSED_CSV, TRAIN_CSV  # noqa: E402
from explain import explain_one  # noqa: E402
from predict import load_all_models, load_model, predict_frame, review_priority, validate_frame  # noqa: E402

DISCLAIMER = ("Educational research prototype. Predictions show resemblance to expert-labelled "
              "CTG records, not clinical outcomes, and must not be used for diagnosis.")


@lru_cache(maxsize=1)
def metrics() -> dict:
    """Saved training metrics (best model, cross-validation and hold-out scores)."""
    with open(METRICS_JSON) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def dataset() -> pd.DataFrame:
    """The processed CTG table with a readable `label` column added."""
    df = pd.read_csv(PROCESSED_CSV)
    df["label"] = df["fetal_health"].map(CLASS_NAMES)
    return df


@lru_cache(maxsize=1)
def holdout() -> pd.DataFrame:
    """The held-out test records with a readable `label` column added."""
    df = pd.read_csv(HOLDOUT_CSV)
    df["label"] = df["fetal_health"].map(CLASS_NAMES)
    return df


@lru_cache(maxsize=1)
def train_frame() -> pd.DataFrame:
    """The training split, used as the SHAP background."""
    return pd.read_csv(TRAIN_CSV)


def model_name() -> str:
    """Name of the model chosen at training time."""
    return metrics()["best_model"]


def predict_with_explanation(features: dict):
    """Predict one record and return (result, SHAP explanation, per-model probabilities)."""
    X = pd.DataFrame([features])[FEATURES]
    result = predict_frame(X)[0]
    explanation = explain_one(load_model(), X, background=train_frame())
    comparison = {}
    for name, pipe in load_all_models().items():
        p = pipe.predict_proba(X)[0]
        comparison[name] = {c: float(v) for c, v in zip(CLASS_LIST, p, strict=True)}
    return result, explanation, comparison


__all__ = ["CLASS_LIST", "FEATURES", "FEATURE_INFO", "DISCLAIMER", "metrics", "dataset", "holdout",
           "model_name", "predict_frame", "predict_with_explanation", "validate_frame",
           "review_priority", "load_model"]
