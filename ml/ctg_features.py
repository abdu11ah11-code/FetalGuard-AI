"""Approximate the 21 UCI / SisPorto CTG features from raw FHR and UC signals.

The UCI Cardiotocography dataset (the one FetalGuard was trained on) was produced by the
SisPorto 2.0 program, whose exact algorithms are not public. This module re-implements the
published definitions closely enough to give the same *kind* of numbers, in the same units,
so raw-signal datasets such as JNU-CTG can be turned into a table with the columns in
``config.FEATURES``. Values are approximations: a model trained on UCI should be re-trained
(or at least re-validated) on these features rather than applied as is.

Units follow UCI: event counts are per second of recording (AC, FM, UC, DL, DS, DP),
variability in bpm (labelled "ms" in the dashboard to match the UCI documentation), and
histogram features in bpm.

Known gaps
    FM (fetal movement) needs a maternal movement marker, which raw FHR/UC files do not
    have, so it is returned as 0.0.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

FS = 4.0  # samples per second used by JNU-CTG and most CTG monitors

FHR_MIN, FHR_MAX = 50.0, 220.0  # physiologically plausible FHR range
MAX_GAP_S = 15.0                # interpolate gaps up to this long; longer gaps stay missing


def clean_fhr(fhr, fs=FS, max_gap_s=MAX_GAP_S):
    """Zeros and implausible values -> NaN, then linear interpolation of short gaps."""
    x = np.asarray(fhr, dtype=float).copy()
    x[(x < FHR_MIN) | (x > FHR_MAX)] = np.nan  # zeros (dropouts) fall below FHR_MIN
    s = pd.Series(x)
    limit = int(max_gap_s * fs)
    return s.interpolate(limit=limit, limit_area="inside").to_numpy()


def clean_uc(uc, fs=FS, max_gap_s=MAX_GAP_S):
    """Uterine activity with negative readings removed and gaps up to ``max_gap_s`` filled in."""
    x = np.asarray(uc, dtype=float).copy()
    x[x < 0] = np.nan
    s = pd.Series(x)
    return s.interpolate(limit=int(max_gap_s * fs), limit_area="inside").to_numpy()


def _runs(mask):
    """(start, end) index pairs of consecutive True runs, end exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def _rolling_median(x, win):
    """Centred moving median that still answers near gaps and at the ends of the trace."""
    return pd.Series(x).rolling(win, center=True, min_periods=max(1, win // 4)).median().to_numpy()


def baseline(fhr, fs=FS):
    """Mean FHR (rounded to 1 bpm) over stable periods, excluding accelerations and decelerations.

    A 10-minute moving median gives a first baseline; samples more than 10 bpm away from it are
    treated as transient and removed; the baseline is the median of what remains (FIGO rounds to 5 bpm,
    SisPorto and UCI report whole bpm).
    """
    x = np.asarray(fhr, float)
    valid = ~np.isnan(x)
    if valid.sum() < fs * 60:
        return float("nan")
    ref = _rolling_median(x, int(600 * fs))
    stable = valid & (np.abs(x - ref) <= 10)
    if stable.sum() < fs * 60:
        stable = valid
    return float(np.round(np.median(x[stable])))


def _events(fhr, base_curve, fs, sign, min_amp=15.0, min_dur_s=15.0):
    """Accelerations (sign=+1) or decelerations (sign=-1): >= min_amp bpm from baseline for >= min_dur_s."""
    x = np.asarray(fhr, float)
    dev = sign * (x - base_curve)
    events = []
    for a, b in _runs(np.nan_to_num(dev, nan=-np.inf) >= min_amp):
        dur = (b - a) / fs
        if dur >= min_dur_s:
            events.append((a, b, dur, float(np.nanmax(dev[a:b]))))
    return events


def short_term_variability(fhr, fs=FS):
    """SisPorto-style STV: |difference| between consecutive 1-second FHR means.

    Returns (ASTV % of seconds with STV < 1 bpm, MSTV mean STV).
    """
    n = int(len(fhr) // fs)
    sec = np.nanmean(np.asarray(fhr[: int(n * fs)], float).reshape(n, int(fs)), axis=1) if n else np.array([])
    d = np.abs(np.diff(sec))
    d = d[~np.isnan(d)]
    if d.size == 0:
        return float("nan"), float("nan")
    return float(100.0 * np.mean(d < 1.0)), float(np.mean(d))


def _artefact_free(fhr, base_curve, max_dev=60.0):
    """Drop samples more than max_dev bpm from the local baseline (probe jumps, maternal pick-up)."""
    x = np.asarray(fhr, float).copy()
    if base_curve is not None:
        x[np.abs(x - base_curve) > max_dev] = np.nan
    return x


def long_term_variability(fhr, fs=FS, base_curve=None):
    """LTV per minute = robust range (5th to 95th percentile) of the 1-second FHR means in that minute.

    Working on 1-second means and a percentile range keeps single-sample artefact spikes from
    inflating LTV. Returns (ALTV % of minutes with LTV < 5 bpm, MLTV mean LTV).
    """
    x = _artefact_free(fhr, base_curve)
    n = int(len(x) // fs)
    if n < 60:
        return float("nan"), float("nan")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sec = np.nanmean(x[: int(n * fs)].reshape(n, int(fs)), axis=1)
    ltv = []
    for m in range(n // 60):
        seg = sec[m * 60:(m + 1) * 60]
        seg = seg[~np.isnan(seg)]
        if seg.size >= 30:
            lo, hi = np.percentile(seg, [5, 95])
            ltv.append(hi - lo)
    if not ltv:
        return float("nan"), float("nan")
    ltv = np.asarray(ltv)
    return float(100.0 * np.mean(ltv < 5.0)), float(np.mean(ltv))


def contractions(uc, fs=FS, min_rise=15.0, min_dur_s=30.0):
    """Count contractions: UC above its resting tone by >= min_rise units for >= min_dur_s."""
    x = np.asarray(uc, float)
    if np.all(np.isnan(x)):
        return 0
    smooth = pd.Series(x).rolling(int(10 * fs), center=True, min_periods=1).mean().to_numpy()
    tone = pd.Series(smooth).rolling(int(600 * fs), center=True, min_periods=1).quantile(0.1).to_numpy()
    above = np.nan_to_num(smooth - tone, nan=-np.inf) >= min_rise
    return sum(1 for a, b in _runs(above) if (b - a) / fs >= min_dur_s)


def histogram_features(fhr):
    """UCI histogram block computed on the 1-bpm histogram of valid FHR samples."""
    x = np.asarray(fhr, float)
    x = np.round(x[~np.isnan(x)])
    if x.size == 0:
        keys = ["Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
        return {k: float("nan") for k in keys}
    lo, hi = int(x.min()), int(x.max())
    counts = np.bincount((x - lo).astype(int), minlength=hi - lo + 1)
    # peaks: local maxima of the lightly smoothed histogram holding at least 1% of samples
    sm = np.convolve(counts, np.ones(5) / 5, mode="same")
    thr = 0.01 * x.size
    peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] >= thr]
    mode = float(lo + int(np.argmax(counts)))
    mean = float(np.mean(x))
    median = float(np.median(x))
    # tendency: -1 left asymmetric, 0 symmetric, 1 right asymmetric
    skew_gap = mean - mode
    tendency = 0.0 if abs(skew_gap) < 2.0 else float(np.sign(skew_gap))
    return {
        "Width": float(hi - lo),
        "Min": float(lo),
        "Max": float(hi),
        "Nmax": float(max(len(peaks), 1)),
        "Nzeros": float(int(np.sum(counts == 0))),
        "Mode": mode,
        "Mean": round(mean, 1),
        "Median": median,
        "Variance": round(float(np.var(x)), 1),
        "Tendency": tendency,
    }


def extract_uci_features(fhr_raw, uc_raw, fs=FS):
    """Return a dict with the 21 UCI feature names for one recording."""
    fhr = clean_fhr(fhr_raw, fs)
    uc = clean_uc(uc_raw, fs)
    duration_s = len(fhr) / fs

    lb = baseline(fhr, fs)
    base_curve = _rolling_median(fhr, int(600 * fs))
    base_curve = np.where(np.isnan(base_curve), lb, base_curve)

    accels = _events(fhr, base_curve, fs, +1)
    decels = _events(fhr, base_curve, fs, -1)
    dp = [d for d in decels if d[2] >= 120]                    # prolonged: >= 2 minutes
    ds = [d for d in decels if d[2] < 120 and d[3] >= 45]      # severe: deep (>= 45 bpm drop)
    dl = [d for d in decels if d[2] < 120 and d[3] < 45]       # light: everything else

    astv, mstv = short_term_variability(fhr, fs)
    altv, mltv = long_term_variability(fhr, fs, base_curve)

    feats = {
        "LB": lb,
        "AC": len(accels) / duration_s,
        "FM": 0.0,
        "UC": contractions(uc, fs) / duration_s,
        "DL": len(dl) / duration_s,
        "DS": len(ds) / duration_s,
        "DP": len(dp) / duration_s,
        "ASTV": round(astv, 1),
        "MSTV": round(mstv, 2),
        "ALTV": round(altv, 1),
        "MLTV": round(mltv, 2),
    }
    feats.update(histogram_features(_artefact_free(fhr, base_curve)))
    return feats


def signal_quality(fhr_raw):
    """Fraction of FHR samples that are missing (0) or implausible."""
    x = np.asarray(fhr_raw, float)
    return float(np.mean((x < FHR_MIN) | (x > FHR_MAX)))
