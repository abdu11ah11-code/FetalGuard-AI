"""Unit tests for the calibration helpers in ml/evaluate.py."""
import numpy as np
import pytest

from evaluate import expected_calibration_error, multiclass_brier, reliability_bins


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
