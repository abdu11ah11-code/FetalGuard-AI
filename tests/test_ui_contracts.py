"""The offline preview checker must hold the same feature and class order as the model."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_ui_contracts as ui

from config import CLASS_LIST, FEATURE_INFO, FEATURES


def test_checker_keys_and_classes_match_the_model():
    assert ui.KEYS == FEATURES
    assert ui.CLASSES == CLASS_LIST


def test_metadata_returns_units_in_feature_order():
    meta = {"classes": CLASS_LIST, "features": [{"key": k, "unit": FEATURE_INFO[k][1]} for k in FEATURES]}
    units = ui.metadata(meta)
    assert units[0] == ("LB", "bpm") and len(units) == 21


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"classes": CLASS_LIST[::-1], "features": []}, "class order"),
        ({"classes": CLASS_LIST, "features": [{"key": k, "unit": ""} for k in FEATURES[::-1]]}, "feature order"),
    ],
)
def test_metadata_refuses_reordered_classes_or_features(meta, message):
    with pytest.raises(ValueError, match=message):
        ui.metadata(meta)


def test_check_raises_with_its_message():
    ui.check(True, "unused")
    with pytest.raises(ValueError, match="held-out count"):
        ui.check(False, "held-out count")
