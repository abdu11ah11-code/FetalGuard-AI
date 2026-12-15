import pandas as pd
import pytest

from config import FEATURES, HOLDOUT_CSV, PROCESSED_CSV, TARGET, TRAIN_CSV
from preprocessing import load_from_bundled, remove_duplicates, validate_data


def test_bundled_data_has_expected_shape_and_classes():
    df = validate_data(load_from_bundled())
    assert df.shape == (2126, 22)
    assert list(df.columns) == FEATURES + [TARGET]
    assert df[TARGET].value_counts().sort_index().tolist() == [1655, 295, 176]


def test_validate_rejects_bad_labels():
    df = load_from_bundled().head(5).copy()
    df.loc[0, TARGET] = 4
    with pytest.raises(ValueError, match="Invalid target"):
        validate_data(df)


def test_validate_rejects_missing_values():
    df = load_from_bundled().head(5).copy()
    df.loc[0, "LB"] = None
    with pytest.raises(ValueError, match="Missing"):
        validate_data(df)


def test_validate_rejects_wrong_columns():
    df = load_from_bundled().head(5).drop(columns=["LB"])
    with pytest.raises(ValueError):
        validate_data(df)


def test_duplicates_removed():
    df, n = remove_duplicates(validate_data(load_from_bundled()))
    assert n == 13
    assert not df.duplicated().any()


def test_split_is_stratified_and_disjoint():
    tr, ho = pd.read_csv(TRAIN_CSV), pd.read_csv(HOLDOUT_CSV)
    full = pd.read_csv(PROCESSED_CSV)
    assert len(tr) + len(ho) == len(full)
    assert set(tr["record_id"]).isdisjoint(ho["record_id"])
    # no feature row appears on both sides (leakage check)
    merged = tr[FEATURES].merge(ho[FEATURES], how="inner")
    assert merged.empty
    p_tr = tr[TARGET].value_counts(normalize=True).sort_index()
    p_ho = ho[TARGET].value_counts(normalize=True).sort_index()
    assert (p_tr - p_ho).abs().max() < 0.01
