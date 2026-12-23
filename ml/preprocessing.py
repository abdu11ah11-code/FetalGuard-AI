"""Phase 2: download, select features, validate labels and write CSV files.

    python ml/preprocessing.py            # try UCI (dataset 193), fall back to the bundled CSV
    python ml/preprocessing.py --offline  # use the bundled CSV only

Outputs
    data/raw/cardiotocography.csv     the 21 features + label as downloaded
    data/processed/fetal_health.csv   validated, de-duplicated data used for training
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, KAGGLE_TO_UCI, PROCESSED_CSV, PROCESSED_DIR, RAW_DIR, TARGET  # noqa: E402

BUNDLED_CSV = RAW_DIR / "fetal_health_kaggle.csv"


def load_from_uci():
    """Fetch UCI Cardiotocography (id 193). Needs internet access."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=193)
    X = dataset.data.features.copy()
    y = dataset.data.targets["NSP"].copy()
    X = X[FEATURES].apply(pd.to_numeric, errors="raise")  # CLASS and NSP are never predictors
    df = X.copy()
    df[TARGET] = pd.to_numeric(y, errors="raise")
    return df


def load_from_bundled(path=BUNDLED_CSV):
    """Load the Kaggle mirror of the same records and rename columns to UCI names."""
    raw = pd.read_csv(path)
    df = raw.rename(columns=KAGGLE_TO_UCI)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Bundled CSV is missing columns: {missing}")
    return df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="raise")


def load_dataset(offline=False):
    """Return (data, source description), trying UCI first unless `offline`."""
    if not offline:
        try:
            df = load_from_uci()
            print("Loaded UCI dataset 193 via ucimlrepo.")
            return df, "UCI ML Repository (id 193)"
        except Exception as exc:  # no internet, blocked host, API change
            print(f"UCI download failed ({type(exc).__name__}: {exc}). Using bundled copy.")
    df = load_from_bundled()
    print(f"Loaded bundled copy: {BUNDLED_CSV.name}")
    return df, "Bundled Kaggle mirror of UCI CTG"


def validate_data(df):
    """Check for missing values, labels 1-3 and the 21 features in order; cast labels to int."""
    if df.isnull().any().any():
        raise ValueError("Missing values detected.")
    if not set(df[TARGET]).issubset({1, 2, 3}):
        raise ValueError("Invalid target labels.")
    if len(df.columns) != 22:
        raise ValueError("Unexpected column count.")
    if list(df.columns[:21]) != FEATURES:
        raise ValueError("Feature columns are not in the expected order.")
    df = df.copy()
    df[TARGET] = df[TARGET].astype(int)
    return df


def remove_duplicates(df):
    """Exact duplicate rows would leak between train and test, so drop them before splitting."""
    n = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip the UCI download")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df, source = load_dataset(offline=args.offline)
    df.to_csv(RAW_DIR / "cardiotocography.csv", index=False)
    df = validate_data(df)

    print("Source:", source)
    print("Dataset shape:", df.shape)
    print("Input features:", len(FEATURES))
    print("Missing values:", int(df.isnull().sum().sum()))
    print(df[TARGET].value_counts().sort_index().to_string())
    df, n_dup = remove_duplicates(df)
    print("Duplicate rows removed:", n_dup)
    print("Shape after de-duplication:", df.shape)
    print(df.head())
    df.to_csv(PROCESSED_CSV, index=False)
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
