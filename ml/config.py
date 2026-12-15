"""Shared constants for the FetalGuard AI ML pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

PROCESSED_CSV = PROCESSED_DIR / "fetal_health.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
HOLDOUT_CSV = PROCESSED_DIR / "holdout.csv"
BEST_MODEL = MODELS_DIR / "best_model.joblib"
ALL_MODELS = MODELS_DIR / "all_models.joblib"
METRICS_JSON = MODELS_DIR / "metrics.json"

SEED = 42
TARGET = "fetal_health"

FEATURES = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP",
    "ASTV", "MSTV", "ALTV", "MLTV",
    "Width", "Min", "Max", "Nmax", "Nzeros",
    "Mode", "Mean", "Median", "Variance", "Tendency",
]

CLASS_NAMES = {1: "Normal", 2: "Suspect", 3: "Pathological"}
CLASS_LIST = ["Normal", "Suspect", "Pathological"]

# Meaning, unit and dashboard group of each feature (guide section 4).
FEATURE_INFO = {
    "LB":       ("Baseline fetal heart rate", "bpm", "Heart rate"),
    "AC":       ("Accelerations", "per second", "Accelerations & movement"),
    "FM":       ("Fetal movement", "per second", "Accelerations & movement"),
    "UC":       ("Uterine contractions", "per second", "Contractions & decelerations"),
    "DL":       ("Light decelerations", "per second", "Contractions & decelerations"),
    "DS":       ("Severe decelerations", "per second", "Contractions & decelerations"),
    "DP":       ("Prolonged decelerations", "per second", "Contractions & decelerations"),
    "ASTV":     ("Abnormal short-term variability", "% of time", "Variability"),
    "MSTV":     ("Mean short-term variability", "ms", "Variability"),
    "ALTV":     ("Abnormal long-term variability", "% of time", "Variability"),
    "MLTV":     ("Mean long-term variability", "ms", "Variability"),
    "Width":    ("Histogram width", "bpm", "FHR histogram"),
    "Min":      ("Histogram minimum", "bpm", "FHR histogram"),
    "Max":      ("Histogram maximum", "bpm", "FHR histogram"),
    "Nmax":     ("Histogram number of peaks", "count", "FHR histogram"),
    "Nzeros":   ("Histogram number of zeros", "count", "FHR histogram"),
    "Mode":     ("Histogram mode", "bpm", "FHR histogram"),
    "Mean":     ("Histogram mean", "bpm", "FHR histogram"),
    "Median":   ("Histogram median", "bpm", "FHR histogram"),
    "Variance": ("Histogram variance", "bpm²", "FHR histogram"),
    "Tendency": ("Histogram tendency", "-1 / 0 / 1", "FHR histogram"),
}

# Column names used by the Kaggle "Fetal Health Classification" mirror of the same
# 2,126 UCI records, mapped onto the UCI short names used everywhere in this project.
KAGGLE_TO_UCI = {
    "baseline value": "LB",
    "accelerations": "AC",
    "fetal_movement": "FM",
    "uterine_contractions": "UC",
    "light_decelerations": "DL",
    "severe_decelerations": "DS",
    "prolongued_decelerations": "DP",
    "abnormal_short_term_variability": "ASTV",
    "mean_value_of_short_term_variability": "MSTV",
    "percentage_of_time_with_abnormal_long_term_variability": "ALTV",
    "mean_value_of_long_term_variability": "MLTV",
    "histogram_width": "Width",
    "histogram_min": "Min",
    "histogram_max": "Max",
    "histogram_number_of_peaks": "Nmax",
    "histogram_number_of_zeroes": "Nzeros",
    "histogram_mode": "Mode",
    "histogram_mean": "Mean",
    "histogram_median": "Median",
    "histogram_variance": "Variance",
    "histogram_tendency": "Tendency",
}
