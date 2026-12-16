# Larger CTG datasets for FetalGuard AI

FetalGuard currently trains on the UCI Cardiotocography data (2,126 records, 21 SisPorto features,
Normal / Suspect / Pathological). This note compares the public CTG datasets that are larger or
otherwise useful, and explains how to use the one we recommend. Survey done December 2026.

## Comparison

| Dataset | Size | Signals | Labels | Access | Fit with FetalGuard |
|---|---|---|---|---|---|
| **JNU-CTG v1.0.0** (Jinan University, 2026) — **recommended** | **20,769 recordings** (30 min each, ≈10,400 hours) from 12,606 pregnancies | Raw FHR + UC, 4 Hz, antepartum | Expert FIGO label Normal / Abnormal (46% / 54%), Apgar 1/5/10 min with sub-scores, neonatal asphyxia (0.7%), 215 clinical columns, 108 pre-computed features | **Open, CC BY 4.0**, one 157 MB zip on [Zenodo](https://doi.org/10.5281/zenodo.21800730) | Good. Antepartum like UCI. Labels are binary, and the 21 UCI features must be computed from the raw signal (done by `ml/ctg_features.py`) |
| UCI Cardiotocography / Kaggle *fetal_health* (current) | 2,126 records | Pre-computed SisPorto features only | NSP 3-class + FHR pattern class | Open, CC BY 4.0 | Current training set |
| CTU-UHB (PhysioNet) | 552 recordings, up to 90 min | Raw FHR + UC, 4 Hz, intrapartum | Cord pH, base excess, Apgar | Open (ODC-By) | Small, intrapartum, outcome labels rather than FIGO classes |
| FHRMA (Lille) | ≈150 recordings, 66 with full expert morphology annotation | Raw FHR + UC | Baseline, accelerations, decelerations annotated sample-by-sample | Open, research code GPL-3.0 | Very useful to validate the feature extractor, too small to train on |
| FHRMA-DB 2024 (Lille, crowd-annotation project) | Growing, size not published | Raw FHR / MHR / UC | FIGO 2015 morphology per sample | Contributors only now, public release promised after a later competition | Watch |
| CTGDL (Zenodo, 2025) | Repackages CTU-UHB + FHRMA (+ SPaM metadata) | Normalised signals | As in sources | CC BY 4.0 | Convenience bundle, not new recordings |
| SPaM 2017 challenge (Lyon and others) | Few hundred intrapartum recordings (figure not verified) | Raw FHR + UC | Cord pH | Data use agreement, not hosted openly | Small, gated |
| APHP-CTG (Paris, *Sci Data* 2026) | Multicentre intrapartum (size not confirmed) | Raw FHR + UC | Neonatal acidaemia | Described as open access; no download link found yet | Watch |
| Oxford (OxSys / Dawes-Redman archive) | >100,000 recordings | Raw | Outcomes | **Not public**: collaboration only | Not usable |
| Stockholm STHLM (Karolinska) | 30,871 deliveries | Raw, intrapartum | Apgar, pH, registry outcomes | **Not public** | Not usable |

**Bottom line.** JNU-CTG is about 10× the current dataset and roughly 38× CTU-UHB, and it is freely
downloadable. Nothing larger is openly available: the bigger archives (Oxford, Stockholm) need a
formal research collaboration.

## How to use JNU-CTG

```bash
python ml/jnu_ctg.py download   # 157 MB from Zenodo, MD5-checked, extracted to data/external/jnu_ctg/ (git-ignored)
python ml/jnu_ctg.py info       # cohort summary
python ml/jnu_ctg.py build      # 21 UCI-style features per recording -> data/processed/jnu_ctg_uci_features.csv
python ml/jnu_ctg.py baseline   # patient-grouped 5-fold CV, Normal vs Abnormal
```

In Python:

```python
from ml import jnu_ctg
meta = jnu_ctg.load_metadata()                      # 20,769 x 215
fhr, uc = jnu_ctg.load_waveform(meta.record_id[0])  # 7,200 samples each, zeros -> NaN
X, ids = jnu_ctg.load_signals()                     # (n, 2, 7200) array for a 1D CNN
```

### Things to get right

1. **Split by patient.** 40% of pregnancies have 2–10 recordings. Use `StratifiedGroupKFold` on
   `patient_id` (as `baseline` does) or `load_metadata(one_per_patient=True)` (12,606 rows).
2. **Labels are binary.** JNU's FIGO label is Normal / Abnormal, so it cannot be merged directly with
   UCI's Normal / Suspect / Pathological. Options: (a) train a separate Normal-vs-Abnormal screening
   model on JNU; (b) pre-train on JNU and fine-tune the 3-class head on UCI; (c) collapse UCI to
   Normal vs (Suspect + Pathological) and train one binary model on both.
3. **Features are approximate.** UCI's 21 features come from SisPorto, whose algorithms are not public.
   `ml/ctg_features.py` follows the published definitions (baseline, ≥15 bpm / ≥15 s accelerations and
   decelerations, 1-s STV, 1-min LTV, FHR histogram). FM is always 0 because raw files carry no
   movement marker. Re-train on these features rather than applying the UCI model to them.
4. **Missing samples are 0** in the raw files (≈6% of FHR samples on average). The extractor treats
   them as missing and interpolates gaps up to 15 s; `fhr_missing` in the feature table lets you drop
   poor-quality traces.
5. **Cite it.** CC BY 4.0 requires attribution: Bai J. et al., *JNU-CTG: A Large-Scale Continuous
   Cardiotocography Dataset for Fetal Well-being Assessment*, Zenodo, doi:10.5281/zenodo.21800730 (2026).

## Sources

- JNU-CTG on Zenodo: https://zenodo.org/records/21800730 (README and archive inspected directly)
- CTU-UHB on PhysioNet: https://www.physionet.org/content/ctu-uhb-ctgdb/1.0.0/
- FHRMA toolbox: https://mathworks.com/matlabcentral/fileexchange/115890-fetal-heart-rate-morphological-analysis-toolbox-fhrma
- FHRMA-DB 2024 project: https://aim-ctg.univ-catholille.fr/instructions.php
- CTGDL bundle: https://zenodo.org/records/18034361
- Cross-database CTG evaluation (IEEE JTEHM 2025): https://doi.org/10.1109/jtehm.2025.3548401
- CTG-FM foundation model paper, describing STHLM and JNU-CTG: https://arxiv.org/html/2612.12089
- Oxford antepartum monitoring group: https://www.wrh.ox.ac.uk/research/antepartum-monitoring
