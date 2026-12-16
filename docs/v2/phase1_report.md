# Phase 1 report: data engineering

Every number below is produced by `scripts/v2/phase1_build.py` and `scripts/v2/validate_features.py`
and stored in `reports/v2/phase1/summary.json` and `reports/v2/phase1/feature_validation.json`.
Re-run them to regenerate.

```
python scripts/v2/download_data.py all          # UCI xls (0.3 MB), CTU-UHB (40 MB), JNU-CTG (157 MB)
python scripts/v2/phase1_build.py               # loaders, preprocessing, features, splits, summary
python scripts/v2/validate_features.py          # STV calibration and UCI / JNU feature agreement
pytest tests/test_v2_*.py
```

## 1. What was built

| Module | Purpose |
|---|---|
| `fetalguard/data/uci.py` | UCI table joined with the original `CTG.xls`, which carries the exam `FileName`, date, segment start/end and the 10-class pattern. |
| `fetalguard/data/ctu_uhb.py` | Built-in WFDB reader (cross-checked against the `wfdb` package in the tests), with all 29 clinical header fields. |
| `fetalguard/data/jnu.py` | JNU-CTG on top of PR 4's downloader and loader, grouped by pregnancy. |
| `fetalguard/signal/preprocess.py` | Resampling to 4 Hz, signal loss, range check, Bernardes / Chudacek spike rule, maternal-heart-rate heuristics, gap filling only up to 15 s. Each sample gets a status code. |
| `fetalguard/signal/quality.py` | Quality score per 60 s segment and per recording, with good / acceptable / poor grades. |
| `fetalguard/features/figo.py` | FIGO 2015 and NICE 2022 features: baseline, accelerations, decelerations typed as early / late / variable / prolonged, contractions, variability bandwidth, Dawes-Redman STV/LTV, a sinusoidal check, and a rule-based FIGO class with its reasons. |
| `fetalguard/features/uci_compat.py` | The 21 UCI / SisPorto columns computed from raw signals. |
| `fetalguard/labels.py` | Explicit mapping into 10 harmonised label columns. A label a dataset can't provide is NaN, never imputed. |
| `fetalguard/splits.py` | Grouped, stratified test set plus 5 CV folds, with a leakage assertion. |
| `fetalguard/pipeline.py` | `process_record`, the single entry point that later phases and the API will use. |

Tests: 53 pass (`tests/test_v2_signal_features.py`, `tests/test_v2_data.py` and the existing v1
suites). The signal tests use synthetic traces with known ground truth: gaps, spikes, halving,
maternal-rate plateaus, a true deceleration that must not be flagged, a known baseline, known
accelerations, late / variable / prolonged decelerations, reduced variability and bradycardia.

## 2. Datasets

### 2.1 UCI Cardiotocography (Kaggle fetal_health)

| | |
|---|---|
| Rows (segments) | 2,126 |
| Distinct exams (`FileName`) | **352** |
| Segments per exam | median 4, IQR 2-8, max 34 |
| Exams whose segments carry different NSP labels | 88 |
| Exact duplicate rows | 24, all within the same exam |
| Segment length | median 799 s (13.3 min), IQR 613-1,041 s, range 117-3,599 s |
| Classes (NSP) | Normal 1,655 (77.8 %), Suspect 295 (13.9 %), Pathological 176 (8.3 %) |
| Missing values | none in the 21 features. FM can't be derived from raw FHR/UC (see 4.3). |
| Exam dates | 1980-01-04 to 1998-06-06 (the 1980 date looks like a data-entry default) |

**The main Phase 1 finding is that v1's evaluation leaked.** The 2,126 rows are segments of only
352 exams, and v1 split them at random. In a controlled experiment, the same XGBoost was run on
the same data with 5-fold CV over 5 seeds (`leakage_experiment` in `phase1_build.py`):

| CV scheme | Accuracy | Balanced acc. | Macro-F1 | Pathological recall | Suspect recall |
|---|---|---|---|---|---|
| Random rows (v1 style) | 0.956 ± 0.003 | 0.911 ± 0.006 | 0.922 ± 0.005 | 0.928 ± 0.012 | 0.822 ± 0.013 |
| Grouped by exam | 0.916 ± 0.005 | 0.856 ± 0.005 | 0.858 ± 0.008 | 0.860 ± 0.013 | 0.758 ± 0.018 |

Grouping by exam costs 6.4 points of macro-F1 and 6.8 points of Pathological recall. The v1
numbers were optimistic, and all v2 UCI results use exam-grouped splits.

Split saved to `data/splits/uci.csv`: the test set has 425 segments from 71 exams (331 / 59 / 35
by class), and the dev set has 5 folds of about 340 segments and 54-58 exams each.

Limitation: `FileName` identifies an exam, not a woman. If one woman had several exams under
different file names, some leakage could remain. UCI gives no patient id, so this can't be fixed.

### 2.2 CTU-UHB intrapartum CTG (PhysioNet)

| | |
|---|---|
| Recordings | 552, one per delivery, so groups = recordings |
| Length | median 71.7 min, range 60-90 min, 4 Hz FHR + UC |
| Signal source | ultrasound 413, scalp ECG 102, ultrasound then scalp ECG 35, unknown 2 |
| Gestation | 37-43 weeks (median 40), all singleton, term |
| pH < 7.05 (acidaemia) | **40 (7.2 %)** |
| pH < 7.15 | 105 (19.0 %) |
| Metabolic acidosis (pH < 7.05 and BDecf >= 12) | 18 of 541 (3.3 %) |
| Apgar 1 min < 7 / 5 min < 7 | 68 (12.3 %) / 19 (3.4 %) |
| Composite adverse (acidaemia or Apgar5 < 7) | 52 (9.4 %) |
| Missing clinical fields | BDecf / pCO2 / BE 2.0 %, gravidity 0.7 %, presentation 0.5 %, weight 0.2 % |

Signal quality (whole recording): median score 0.84 (IQR 0.75-0.92); 261 good, 266 acceptable,
25 poor. The median FHR signal loss is 12.3 % (IQR 4.5-22.4 %, max 51.9 %). Spikes removed:
median 0 %, max 0.7 %. Maternal-rate flags: 197 recordings have at least one flagged stretch, with
a median of 0 % and a maximum of 4.0 % of samples. Scalp-ECG recordings have better quality (median
0.92) than ultrasound ones (0.83).

**Second finding: signal quality is confounded with the outcome.** In the last 30 minutes, 19 of
104 poor-quality recordings were acidaemic (18 %), against 10 of 197 acceptable (5 %) and 11 of 251
good (4 %). A model can learn "signal loss means acidaemia" instead of physiology. Phase 3 will
report results stratified by quality and include quality as an explicit ablation.

The rule-based FIGO class on the last 30 minutes is Normal 102, Suspicious 424, Pathological 10,
and indeterminate 16 (too much signal loss for a baseline). Acidaemia rates are 6.9 %, 5.9 % and
30 % respectively. The rule-based class separates only its small Pathological tier from the
rest, which is in line with the low inter-observer agreement and the weak link between FIGO class
and pH reported for CTU-UHB in the literature. These rule outputs are auxiliary features and
explanations, never evaluation targets.

Split saved to `data/splits/ctu_uhb.csv`, stratified on pH < 7.05: 111 test recordings (8
acidaemic) and 5 dev folds of 88-89 (6-7 acidaemic each). With 40 positives, every CTU-UHB
estimate will have wide confidence intervals, and Phase 3 will report them.

### 2.3 JNU-CTG

_Pending: the 157 MB archive was still downloading on this PC when this report was written. This
section is filled by re-running `phase1_build.py`, which adds `summary.json["jnu"]`._

## 3. Label strategy

| Dataset | Source value | Harmonised label |
|---|---|---|
| UCI | NSP = 1 / 2 / 3 | `y_ctg3` = 0 / 1 / 2; `y_ctg_abn` = 0 / 1 / 1; `y_ctg_path` = 0 / 0 / 1 |
| JNU-CTG | figo_label 0 / 1 | `y_ctg_abn` = 0 / 1 (3-class unknown, so NaN) |
| JNU-CTG | Apgar 1 / 5 < 7, asphyxia | `y_apgar1_low`, `y_apgar5_low`, `y_asphyxia` |
| CTU-UHB | pH < 7.05; < 7.15; pH < 7.05 and BDecf >= 12 | `y_acidemia`, `y_acidemia715`, `y_metabolic` |
| CTU-UHB | Apgar 1 / 5 < 7 | `y_apgar1_low`, `y_apgar5_low` |
| all with outcomes | any of acidaemia, Apgar5 < 7, asphyxia | `y_adverse` (NaN only if every input is missing) |

Interpretation labels (UCI, JNU) and outcome labels (CTU-UHB, JNU outcomes) are kept apart, and no
outcome claim will be made from an interpretation label. Mapping UCI to the JNU binary label assumes
JNU "Abnormal" means FIGO Suspicious or Pathological. That assumption is checked against the JNU
data dictionary in section 2.3.

## 4. Feature validation against the UCI definitions

### 4.1 What can and cannot be validated
UCI has no raw signals and SisPorto's code is not public, so a sample-by-sample check is impossible.
Three checks were run instead:
1. Ground truth on synthetic traces: 16 tests, all passing.
2. Distribution agreement between UCI and the same 21 features computed from CTU-UHB, measured as
   |median - median_UCI| / IQR_UCI. The JNU comparison is added with section 2.3.
3. Agreement with the 108 engineered features that JNU-CTG ships (pending the download).

### 4.2 STV definition calibration
SisPorto defines abnormal STV as "difference between adjacent signals < 1 bpm" but doesn't state
the epoch length. Epochs from 0.25 to 3.75 s were scored on the first 30 minutes of CTU-UHB (first
stage, with accelerations and decelerations masked). **1.0 s** came closest to UCI (MSTV median
1.36 vs 1.20; ASTV 54 % vs 49 %) and is the default. JNU is the held-out check (pending).

### 4.3 Agreement per feature (UCI vs CTU-UHB first 30 min)

| Agreement | Features (standardised median difference) |
|---|---|
| Good (< 0.4) | LB 0.36, AC 0.12, UC 0.05, ASTV 0.19, MSTV 0.16, ALTV 0.00, Mode 0.05, Mean 0.01, Median 0.05, Min 0.21, Max 0.36, Width 0.34, Tendency 0.00 |
| Expected shift | DL 0.97: labour has more decelerations than UCI's mostly antepartum segments. DS and DP are 0 in both. |
| Not reproducible | MLTV (18.4 vs 7.4 bpm; 1.78), Variance (130 vs 7 bpm²; 5.6), Nmax (6 vs 3), Nzeros (7 vs 0) |
| Not derivable | FM: raw FHR/UC files have no movement channel |

UCI's histogram block is internally inconsistent with a plain FHR histogram. In the first
CTG.xls row, the histogram Mean is 137 while the Max is 126, and the median Variance of 7 bpm² is
impossible for a median Width of 67 bpm. SisPorto's undocumented histogram and LTV definitions can't
be recovered from the published text. **Consequence for Phase 2:** cross-dataset models use the
FIGO features plus the reproducible UCI columns (LB, AC, UC, DL/DP/DS, ASTV, MSTV, ALTV, Mode, Mean,
Median, Min, Max, Width). MLTV, Variance, Nmax, Nzeros and FM are UCI-only.

v1's `ml/ctg_features.py` (PR 4) classed "severe" decelerations by depth (>= 45 bpm). SisPorto
classes them by duration (light < 120 s, prolonged 120-300 s, severe > 300 s), and
`uci_compat` follows SisPorto.

## 5. Preprocessing and quality: limitations
- **Maternal heart rate:** no dataset has a maternal channel, so the halving / doubling and step
  rules are heuristic and unvalidated against a reference. They flag at most 4 % of any CTU-UHB
  recording. Measuring them needs recordings with a simultaneous maternal channel.
- **Quality thresholds** (0.85 / 0.60) are engineering choices. Phase 3 reports results by grade.
- **Deceleration typing** uses onset-to-nadir time and the lag to the nearest contraction peak.
  Toco quality limits the typing: 14 of the median 16 decelerations per CTU-UHB recording are
  typed variable, and late decelerations are rare (median 0).
- The FIGO rule class is a deterministic re-implementation for features and explanations. It is
  not clinically validated.

## 6. Decisions for you

1. **Primary task per dataset (recommended):** UCI 3-class (Pathological recall first), JNU
   Normal / Abnormal, CTU-UHB pH < 7.05, with pH < 7.15 and the composite as secondary targets.
2. **UCI histogram features:** keep MLTV, Variance, Nmax, Nzeros and FM for UCI-only models, but
   drop them from cross-dataset and transfer models (recommended), or drop them everywhere.
3. **CTU-UHB analysis window:** the last 30 minutes (literature standard, recommended) or the last
   60.
4. **Optional extra data for validation:** FHRMA (Boudet et al.) has expert baseline and event
   annotations that would allow a true sample-level validation of baseline and acceleration /
   deceleration detection. It is open on GitHub. Should it be added?
