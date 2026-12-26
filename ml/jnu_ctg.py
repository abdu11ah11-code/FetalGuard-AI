"""JNU-CTG: download, load and turn into FetalGuard-style feature tables.

JNU-CTG (Jinan University, v1.0.0, CC BY 4.0) is the largest open CTG dataset available:
20,769 antepartum 30-minute recordings from 12,606 pregnancies, FHR + UC at 4 Hz, an expert
FIGO label (0 = Normal, 1 = Abnormal), Apgar scores, neonatal asphyxia, 215 metadata columns
and 108 pre-computed signal features. https://doi.org/10.5281/zenodo.21800730

    python ml/jnu_ctg.py download          # ~157 MB zip -> data/external/jnu_ctg/JNU-CTG/
    python ml/jnu_ctg.py info              # cohort summary
    python ml/jnu_ctg.py build             # 21 UCI-style features per recording -> data/processed/jnu_ctg_uci_features.csv
    python ml/jnu_ctg.py baseline          # patient-grouped 5-fold CV of a quick Normal-vs-Abnormal model

Important differences from the UCI data the app is trained on
    * Labels are binary (Normal / Abnormal), not Normal / Suspect / Pathological.
    * Raw signals, not SisPorto output: the 21 UCI features are approximated by ml/ctg_features.py.
    * Patients have 1-10 recordings each. Always split by ``patient_id`` (GroupKFold) or keep
      one recording per patient (``one_per_patient=True``), otherwise scores leak.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, PROCESSED_DIR, ROOT, SEED  # noqa: E402
from ctg_features import extract_uci_features, signal_quality  # noqa: E402

ZENODO_RECORD = "21800730"
ZIP_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files/JNU-CTG.zip?download=1"
ZIP_MD5 = "ac1cfcba2f1b3336596544211d776771"
ZIP_BYTES = 156_915_297

EXTERNAL_DIR = ROOT / "data" / "external" / "jnu_ctg"
ZIP_PATH = EXTERNAL_DIR / "JNU-CTG.zip"
DATA_DIR = EXTERNAL_DIR / "JNU-CTG"
FEATURES_CSV = PROCESSED_DIR / "jnu_ctg_uci_features.csv"

LABEL_COL = "figo_label"
LABEL_NAMES = {0: "Normal", 1: "Abnormal"}


# --------------------------------------------------------------------------- download
def _md5(path, chunk=1 << 20):
    """MD5 of a file, read in chunks so large archives fit in memory."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _download_resumable(url, part, retries=50, timeout=120):
    """Fetch url into `part`, resuming with HTTP Range after timeouts or dropped connections.

    Zenodo can be slow (~1 MB/min on some connections), so a single request often dies part way.
    """
    import time

    for attempt in range(1, retries + 1):
        start = part.stat().st_size if part.exists() else 0
        if start >= ZIP_BYTES:
            return
        req = urllib.request.Request(url, headers={"User-Agent": "fetalguard-ai-downloader"})
        if start:
            req.add_header("Range", f"bytes={start}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "ab" if start else "wb") as f:
                cr = r.headers.get("Content-Range", "")
                if start and r.status == 206 and not cr.startswith(f"bytes {start}-"):
                    # partial content from the wrong offset: appending it would corrupt the file
                    raise OSError(f"unexpected Content-Range {cr!r} for resume at byte {start}")
                if start and r.status != 206:  # server ignored the range and sent the whole file
                    f.seek(0)
                    f.truncate()
                    start = 0
                done = start
                while block := r.read(1 << 16):
                    f.write(block)
                    done += len(block)
                    print(f"\r  {done / 1e6:6.1f} / {ZIP_BYTES / 1e6:.1f} MB", end="", flush=True)
            print()
            if part.stat().st_size >= ZIP_BYTES:
                return
        except (OSError, TimeoutError) as exc:  # URLError, socket timeouts, connection resets
            print(f"\n  interrupted ({type(exc).__name__}: {exc}); retry {attempt}/{retries} in 10 s")
            time.sleep(10)
    raise RuntimeError(f"Download incomplete after {retries} attempts; run the command again to resume.")


def download(dest_dir=EXTERNAL_DIR, url=ZIP_URL, force=False):
    """Download the archive (resumable), check its MD5 and extract it. Returns the dataset folder."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "JNU-CTG.zip"
    data_dir = dest_dir / "JNU-CTG"

    if data_dir.joinpath("metadata.csv").exists() and not force:
        print(f"Already extracted: {data_dir}")
        return data_dir

    if not zip_path.exists() or zip_path.stat().st_size != ZIP_BYTES or force:
        part = zip_path.with_suffix(".zip.part")
        if force and part.exists():
            part.unlink()
        print(f"Downloading JNU-CTG ({ZIP_BYTES / 1e6:.0f} MB) from Zenodo (resumes after errors)...")
        _download_resumable(url, part)
        part.replace(zip_path)

    print("Checking MD5...", end=" ")
    got = _md5(zip_path)
    if got != ZIP_MD5:
        raise RuntimeError(f"MD5 mismatch for {zip_path}: {got} != {ZIP_MD5}. Delete it and retry.")
    print("ok")

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as z:
        root = dest_dir.resolve()
        for member in z.infolist():
            target = (dest_dir / member.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        z.extractall(dest_dir)
    print(f"Done: {data_dir}")
    return data_dir


# --------------------------------------------------------------------------- loading
def _require(data_dir):
    """The dataset folder, or FileNotFoundError saying how to download it."""
    data_dir = Path(data_dir)
    if not (data_dir / "metadata.csv").exists():
        raise FileNotFoundError(
            f"JNU-CTG not found at {data_dir}. Run `python ml/jnu_ctg.py download` first."
        )
    return data_dir


def load_metadata(data_dir=DATA_DIR, one_per_patient=False):
    """All 215 metadata columns, one row per recording (or the first recording of each patient)."""
    meta = pd.read_csv(_require(data_dir) / "metadata.csv", encoding="utf-8-sig", low_memory=False)
    if one_per_patient:
        meta = meta.drop_duplicates("patient_id", keep="first").reset_index(drop=True)
    return meta


def waveform_path(record_id, data_dir=DATA_DIR):
    """Path of one recording's raw 7,200-sample waveform CSV."""
    return Path(data_dir) / "waveforms" / "csv_raw_7200" / f"{record_id}.csv"


def load_waveform(record_id, data_dir=DATA_DIR, zeros_to_nan=True):
    """(fhr, uc) float32 arrays of 7,200 samples at 4 Hz. Missing samples are 0 in the files."""
    wf = pd.read_csv(waveform_path(record_id, data_dir))
    fhr = wf["FHR"].to_numpy(np.float32)
    uc = wf["UC"].to_numpy(np.float32)
    if zeros_to_nan:
        fhr = np.where(fhr == 0, np.nan, fhr).astype(np.float32)
        uc = np.where(uc == 0, np.nan, uc).astype(np.float32)
    return fhr, uc


def load_signals(data_dir=DATA_DIR, record_ids=None, zeros_to_nan=False):
    """Stack waveforms into arrays for deep learning: X with shape (n, 2, 7200), channels FHR, UC."""
    data_dir = _require(data_dir)
    if record_ids is None:
        record_ids = load_metadata(data_dir)["record_id"].tolist()
    X = np.zeros((len(record_ids), 2, 7200), dtype=np.float32)
    for i, rid in enumerate(record_ids):
        fhr, uc = load_waveform(rid, data_dir, zeros_to_nan=zeros_to_nan)
        n = min(len(fhr), 7200)
        X[i, 0, :n], X[i, 1, :n] = fhr[:n], uc[:n]
    return X, list(record_ids)


def provided_feature_columns(meta):
    """The 108 engineered signal features shipped with the dataset (F_*, U_*, FU_*, NetFea_*)."""
    return [c for c in meta.columns if c.startswith(("F_", "U_", "FU_", "NetFea_"))]


# --------------------------------------------------------------------------- feature table
def _features_for(rid, data_dir):
    """UCI-style features of one recording, with its ID and the share of missing or implausible FHR."""
    fhr, uc = load_waveform(rid, data_dir, zeros_to_nan=False)
    feats = extract_uci_features(fhr, uc)
    feats["record_id"] = rid
    feats["fhr_missing"] = signal_quality(fhr)
    return feats


def build_uci_feature_table(data_dir=DATA_DIR, out_csv=FEATURES_CSV, n_jobs=-1, limit=None):
    """Compute the 21 UCI-style features for every recording and save them with ids and labels."""
    from joblib import Parallel, delayed

    data_dir = _require(data_dir)
    meta = load_metadata(data_dir)
    if limit:
        meta = meta.head(limit)
    rows = Parallel(n_jobs=n_jobs, batch_size=64, verbose=5)(
        delayed(_features_for)(rid, data_dir) for rid in meta["record_id"]
    )
    feats = pd.DataFrame(rows)
    keep = ["record_id", "patient_id", LABEL_COL, "neonatal_asphyxia", "apgar_1min", "apgar_5min"]
    table = meta[keep].merge(feats, on="record_id", how="left")
    table = table[keep + FEATURES + ["fhr_missing"]]
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_csv, index=False)
        print(f"Wrote {len(table):,} rows -> {out_csv}")
    return table


# --------------------------------------------------------------------------- quick baseline
def grouped_cv_baseline(X, y, groups, n_splits=5):
    """Patient-grouped CV of a histogram gradient boosting model. Returns per-fold AUC and balanced accuracy."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    aucs, baccs = [], []
    for tr, te in cv.split(X, y, groups):
        clf = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")
        clf.fit(X.iloc[tr], y.iloc[tr])
        p = clf.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], p))
        baccs.append(balanced_accuracy_score(y.iloc[te], (p >= 0.5).astype(int)))
    return np.array(aucs), np.array(baccs)


def run_baseline(data_dir=DATA_DIR, features_csv=FEATURES_CSV, max_missing=0.5):
    """Score both feature sets. Recordings with more than `max_missing` of FHR missing are left out of both."""
    meta = load_metadata(data_dir)
    if Path(features_csv).exists() and max_missing is not None:
        miss = pd.read_csv(features_csv, usecols=["record_id", "fhr_missing"]).set_index("record_id")["fhr_missing"]
        keep = meta["record_id"].map(miss).fillna(1.0) <= max_missing
        print(f"Dropping {int((~keep).sum())} recordings with > {max_missing:.0%} FHR missing")
        meta = meta[keep].reset_index(drop=True)
    y, groups = meta[LABEL_COL].astype(int), meta["patient_id"]
    sets = {"108 provided features": meta[provided_feature_columns(meta)]}
    if Path(features_csv).exists():
        uci = pd.read_csv(features_csv).set_index("record_id").loc[meta["record_id"], FEATURES].reset_index(drop=True)
        sets["21 UCI-style features"] = uci
    else:
        print(f"({features_csv} not found: run `build` to also score the 21 UCI-style features)")
    for name, X in sets.items():
        auc, bacc = grouped_cv_baseline(X.reset_index(drop=True), y, groups)
        print(f"{name:24s}  ROC-AUC {auc.mean():.3f} ± {auc.std():.3f}   balanced acc {bacc.mean():.3f} ± {bacc.std():.3f}")


def info(data_dir=DATA_DIR):
    meta = load_metadata(data_dir)
    print(f"Recordings: {len(meta):,}   patients: {meta['patient_id'].nunique():,}   columns: {meta.shape[1]}")
    for k, v in meta[LABEL_COL].value_counts().sort_index().items():
        print(f"  {LABEL_NAMES.get(int(k), k):8s} {v:6,} ({v / len(meta):.1%})")
    print(f"Neonatal asphyxia: {int(meta['neonatal_asphyxia'].sum())} recordings")
    print(f"Provided engineered features: {len(provided_feature_columns(meta))}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "info", "build", "baseline"])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--force", action="store_true", help="download: re-download and re-extract")
    ap.add_argument("--limit", type=int, help="build: only the first N recordings (quick test)")
    ap.add_argument("--jobs", type=int, default=-1, help="build: parallel workers")
    args = ap.parse_args(argv)

    if args.command == "download":
        download(args.data_dir.parent, force=args.force)
    elif args.command == "info":
        info(args.data_dir)
    elif args.command == "build":
        build_uci_feature_table(args.data_dir, n_jobs=args.jobs, limit=args.limit)
    elif args.command == "baseline":
        run_baseline(args.data_dir)


if __name__ == "__main__":
    main()
