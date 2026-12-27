"""The shared constants must agree with each other, or columns and labels get mixed up."""

from config import CLASS_LIST, CLASS_NAMES, FEATURE_INFO, FEATURES, KAGGLE_TO_UCI


def test_features_are_unique_and_described_in_order():
    assert len(FEATURES) == len(set(FEATURES)) == 21
    assert list(FEATURE_INFO) == FEATURES
    for meaning, unit, group in FEATURE_INFO.values():
        assert meaning and unit and group


def test_kaggle_columns_map_onto_every_feature_once():
    assert sorted(KAGGLE_TO_UCI.values()) == sorted(FEATURES)
    assert list(KAGGLE_TO_UCI.values()) == FEATURES


def test_class_list_follows_the_numeric_labels():
    assert sorted(CLASS_NAMES) == [1, 2, 3]
    assert [CLASS_NAMES[k] for k in sorted(CLASS_NAMES)] == CLASS_LIST
