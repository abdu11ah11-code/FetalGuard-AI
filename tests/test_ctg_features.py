"""Unit tests for the signal helpers in ml/ctg_features.py."""
import numpy as np
import pytest

from ctg_features import FS, _runs


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([], []),
        ([False, False], []),
        ([True, True, True], [(0, 3)]),
        ([True, False, True, True], [(0, 1), (2, 4)]),
        ([False, True, True, False], [(1, 3)]),
    ],
)
def test_runs_finds_true_stretches_with_exclusive_end(mask, expected):
    assert [(int(a), int(b)) for a, b in _runs(np.array(mask, dtype=bool))] == expected


def test_sampling_rate_is_four_hertz():
    assert FS == 4.0
