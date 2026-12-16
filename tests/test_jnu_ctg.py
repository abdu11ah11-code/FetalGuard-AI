"""JNU-CTG loader and UCI-style feature extraction, tested on small synthetic recordings."""
import numpy as np
import pandas as pd
import pytest

from config import FEATURES
from ctg_features import extract_uci_features
import jnu_ctg

FS = 4
N = 7200  # 30 minutes at 4 Hz


def synthetic_trace(seed=0, base=140.0, accel_at=None, decel_at=None, decel_depth=30, decel_len_s=40):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    fhr = base + 4 * np.sin(2 * np.pi * t / 50) + rng.normal(0, 1.0, N)
    if accel_at is not None:
        i = int(accel_at * FS)
        fhr[i:i + 30 * FS] += 25
    if decel_at is not None:
        i = int(decel_at * FS)
        fhr[i:i + int(decel_len_s * FS)] -= decel_depth
    uc = 10 + rng.normal(0, 0.5, N)
    for start in (200, 700, 1200):  # three 60-second contractions
        i = start * FS
        uc[i:i + 60 * FS] += 40 * np.sin(np.linspace(0, np.pi, 60 * FS))
    return np.round(fhr), np.round(uc)


def test_features_on_clean_trace():
    fhr, uc = synthetic_trace(accel_at=300, decel_at=900)
    f = extract_uci_features(fhr, uc)
    assert list(f) == FEATURES
    assert abs(f["LB"] - 140) <= 2
    assert f["AC"] == pytest.approx(1 / 1800)
    assert f["DL"] == pytest.approx(1 / 1800)
    assert f["DS"] == 0 and f["DP"] == 0
    assert f["UC"] == pytest.approx(3 / 1800)
    assert f["Min"] < 115 and f["Max"] > 160
    assert 0 <= f["ASTV"] <= 100 and 0 <= f["ALTV"] <= 100
    assert f["MLTV"] > 5


def test_prolonged_and_severe_decelerations():
    fhr, uc = synthetic_trace(decel_at=600, decel_depth=35, decel_len_s=150)
    assert extract_uci_features(fhr, uc)["DP"] == pytest.approx(1 / 1800)
    fhr, uc = synthetic_trace(decel_at=600, decel_depth=60, decel_len_s=60)
    assert extract_uci_features(fhr, uc)["DS"] == pytest.approx(1 / 1800)


def test_zeros_are_treated_as_missing():
    fhr, uc = synthetic_trace()
    fhr[1000:1020] = 0  # 5 s dropout: interpolated, must not create a deceleration
    f = extract_uci_features(fhr, uc)
    assert f["DL"] == 0 and f["Min"] > 100


@pytest.fixture()
def fake_jnu(tmp_path):
    """A 6-recording, 4-patient folder laid out like the real JNU-CTG archive."""
    root = tmp_path / "JNU-CTG"
    wf_dir = root / "waveforms" / "csv_raw_7200"
    wf_dir.mkdir(parents=True)
    rows = []
    for k, (pid, label) in enumerate([(1, 0), (1, 0), (2, 1), (3, 0), (4, 1), (4, 1)]):
        rid = f"{10000 + k}_1_210208000001"
        fhr, uc = synthetic_trace(seed=k, decel_at=600 if label else None)
        pd.DataFrame({"FHR": fhr.astype(int), "UC": uc.astype(int)}).to_csv(wf_dir / f"{rid}.csv", index=False)
        rows.append({"record_id": rid, "patient_id": pid, "apgar_1min": 9, "apgar_5min": 10,
                     "neonatal_asphyxia": 0, "F_BL": 140.0, "U_M": 1.0, "NetFea_0": 0.1, "figo_label": label})
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False, encoding="utf-8-sig")
    return root


def test_load_metadata_and_waveform(fake_jnu):
    meta = jnu_ctg.load_metadata(fake_jnu)
    assert len(meta) == 6
    assert len(jnu_ctg.load_metadata(fake_jnu, one_per_patient=True)) == 4
    assert jnu_ctg.provided_feature_columns(meta) == ["F_BL", "U_M", "NetFea_0"]
    fhr, uc = jnu_ctg.load_waveform(meta.record_id[0], fake_jnu)
    assert fhr.shape == uc.shape == (N,)
    X, ids = jnu_ctg.load_signals(fake_jnu)
    assert X.shape == (6, 2, N) and ids == meta.record_id.tolist()


def test_build_feature_table(fake_jnu, tmp_path):
    out = tmp_path / "features.csv"
    table = jnu_ctg.build_uci_feature_table(fake_jnu, out_csv=out, n_jobs=1)
    assert out.exists() and len(table) == 6
    assert set(FEATURES) <= set(table.columns)
    assert table[FEATURES].notna().all().all()
    # recordings labelled Abnormal carry the deceleration
    assert (table.loc[table.figo_label == 1, "DL"] > 0).all()


def test_missing_dataset_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        jnu_ctg.load_metadata(tmp_path / "nope")


def test_ltv_and_histogram_ignore_artefact_spikes():
    fhr, uc = synthetic_trace()
    clean = extract_uci_features(fhr, uc)
    spiky = fhr.copy()
    spiky[::400] = 215  # isolated one-sample spikes, like maternal pick-up or probe jumps
    f = extract_uci_features(spiky, uc)
    assert abs(f["MLTV"] - clean["MLTV"]) < 1.5
    assert f["Max"] < 170 and f["Width"] < 60
