"""Unit tests for the signal helpers in ml/ctg_features.py."""
import numpy as np
import pytest

from ctg_features import FS, _runs, clean_fhr, clean_uc, contractions, signal_quality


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


def test_clean_fhr_fills_short_gaps_only():
    fhr = np.full(200, 140.0)
    fhr[10:14] = 0          # 1 s dropout: interpolated
    fhr[50:150] = 0         # 25 s dropout: longer than MAX_GAP_S, stays missing
    out = clean_fhr(fhr)
    assert not np.isnan(out[10:14]).any()
    assert np.isnan(out[50:150]).sum() > 0


def test_clean_fhr_marks_implausible_values_missing():
    out = clean_fhr([300.0, 140.0, 140.0, 30.0])
    assert np.isnan(out[0]) and np.isnan(out[-1])  # edges are never extrapolated
    assert out[1] == 140.0


def test_clean_uc_drops_negative_readings():
    out = clean_uc([10.0, -1.0, 12.0])
    assert out[1] == pytest.approx(11.0)  # interior gap is interpolated


def _uc_with_contractions(starts_s, length_s=60, n=7200):
    uc = np.full(n, 10.0)
    for start in starts_s:
        i = int(start * FS)
        uc[i:i + int(length_s * FS)] += 40 * np.sin(np.linspace(0, np.pi, int(length_s * FS)))
    return uc


def test_contractions_counts_each_rise():
    assert contractions(_uc_with_contractions((200, 700, 1200))) == 3


def test_contractions_ignores_short_bumps_and_missing_signal():
    assert contractions(_uc_with_contractions((300,), length_s=10)) == 0
    assert contractions(np.full(100, np.nan)) == 0


def test_signal_quality_is_share_of_unusable_samples():
    assert signal_quality([140, 0, 140, 300]) == pytest.approx(0.5)
    assert signal_quality([140, 141]) == 0.0
