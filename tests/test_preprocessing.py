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


def test_validate_rejects_reordered_features_and_casts_labels():
    df = load_from_bundled().head(5)
    swapped = df[[FEATURES[1], FEATURES[0], *FEATURES[2:], TARGET]]
    with pytest.raises(ValueError, match="expected order"):
        validate_data(swapped)
    floats = df.astype({TARGET: float})
    assert validate_data(floats)[TARGET].dtype.kind == "i"


def test_bundled_loader_names_missing_columns(tmp_path):
    path = tmp_path / "partial.csv"
    load_from_bundled().head(3).drop(columns=["LB"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns: \\['LB'\\]"):
        load_from_bundled(path)


def test_load_dataset_falls_back_to_the_bundled_copy(monkeypatch):
    import preprocessing

    def offline():
        raise ConnectionError("no network")

    monkeypatch.setattr(preprocessing, "load_from_uci", offline)
    df, source = preprocessing.load_dataset()
    assert source == "Bundled Kaggle mirror of UCI CTG"
    assert len(df) == 2126
    assert preprocessing.load_dataset(offline=True)[1] == source
