import pytest
from pydantic import ValidationError

from backend.schemas import CTGFeatures, PredictRequest
from config import FEATURES


def valid_features():
    values = dict.fromkeys(FEATURES, 0.0)
    values.update(LB=130, Width=60, Min=100, Max=160, Mode=135, Mean=134, Median=135)
    return values


def test_schema_fields_match_the_model_features():
    assert list(CTGFeatures.model_fields) == FEATURES


@pytest.mark.parametrize("field,value", [("LB", 49), ("LB", 251), ("AC", 1.5), ("ASTV", -1),
                                         ("Tendency", 2), ("Variance", 1001)])
def test_out_of_range_measurements_are_rejected(field, value):
    with pytest.raises(ValidationError, match=field):
        CTGFeatures(**{**valid_features(), field: value})


def test_request_defaults():
    req = PredictRequest(features=valid_features())
    assert req.source == "manual" and req.save is True
    assert req.record_id is None and req.reference_label is None


@pytest.mark.parametrize("extra", [{"record_id": "x" * 41}, {"notes": "n" * 501},
                                   {"source": "csv"}, {"reference_label": "normal"}])
def test_request_limits(extra):
    with pytest.raises(ValidationError):
        PredictRequest(features=valid_features(), **extra)
