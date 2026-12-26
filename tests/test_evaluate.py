"""Unit tests for the calibration helpers in ml/evaluate.py."""
import numpy as np
import pandas as pd
import pytest

from evaluate import (
    classification_metrics,
    error_analysis,
    expected_calibration_error,
    multiclass_brier,
    reliability_bins,
)


def test_brier_is_zero_for_perfect_one_hot_predictions():
    proba = np.eye(3)
    assert multiclass_brier([0, 1, 2], proba) == pytest.approx(0.0)


def test_brier_is_two_for_confidently_wrong_predictions():
    proba = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    assert multiclass_brier([0, 1], proba) == pytest.approx(2.0)


def test_reliability_bins_counts_every_record_once():
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1, 1, 1], size=200)
    y = rng.integers(0, 3, size=200)
    bins = reliability_bins(y, proba, n_bins=10)
    assert sum(b["count"] for b in bins) == 200
    for b in bins:
        assert b["lo"] < b["confidence"] <= b["hi"]


def test_ece_is_zero_when_confidence_matches_accuracy():
    # Every record is predicted with confidence 1.0 and is right.
    proba = np.eye(3)[[0, 1, 2, 0]]
    assert expected_calibration_error([0, 1, 2, 0], proba) == pytest.approx(0.0)


def test_classification_metrics_reports_every_class_and_the_confusion_matrix():
    y_true = [0, 0, 1, 2, 2]
    y_pred = [0, 1, 1, 2, 0]
    proba = np.array([[.8, .1, .1], [.3, .6, .1], [.2, .7, .1], [.1, .1, .8], [.5, .2, .3]])
    m = classification_metrics(y_true, y_pred, proba)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert m["pathological_recall"] == pytest.approx(0.5) and m["pathological_precision"] == pytest.approx(1.0)
    assert set(m["per_class"]) == {"Normal", "Suspect", "Pathological"}
    assert m["per_class"]["Pathological"]["support"] == 2
    assert {"roc_auc_ovr", "log_loss", "brier", "ece"} <= set(m)
    assert all(isinstance(m[k], float) for k in ("accuracy", "macro_f1", "brier"))


def test_classification_metrics_without_probabilities_skips_the_calibration_scores():
    m = classification_metrics([0, 1], [0, 1])
    assert "roc_auc_ovr" not in m and "ece" not in m
    assert m["per_class"]["Pathological"]["support"] == 0  # absent class: zeros, no error
    assert m["pathological_recall"] == 0.0


def test_error_analysis_lists_the_most_confident_mistakes_first():
    X = pd.DataFrame({"LB": [120.0] * 4, "ASTV": [50.0] * 4, "ALTV": [0.0] * 4, "DP": [0.0] * 4})
    proba = np.array([[.9, .05, .05], [.2, .7, .1], [.4, .5, .1], [.1, .1, .8]])
    out = error_analysis(["a", "b", "c", "d"], X, np.array([0, 0, 0, 1]), np.array([0, 1, 1, 2]), proba, limit=2)
    assert out["count"] == 3
    assert out["by_pair"] == {"Normal → Suspect": 2, "Suspect → Pathological": 1}
    assert [r["id"] for r in out["records"]] == ["d", "b"]  # limit keeps the two most confident
    assert out["records"][0]["probabilities"] == pytest.approx([.1, .1, .8])
