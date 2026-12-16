"""Download the raw datasets into data/external/ (git-ignored).

    python scripts/v2/download_data.py uci    # UCI archive 193 (CTG.xls with exam file names), 0.3 MB
    python scripts/v2/download_data.py ctu    # CTU-UHB from PhysioNet, 40 MB
    python scripts/v2/download_data.py jnu    # JNU-CTG from Zenodo, 157 MB (resumable, MD5-checked)
    python scripts/v2/download_data.py all
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fetalguard.data import ctu_uhb, uci  # noqa: E402
from fetalguard.paths import CTU_DIR, UCI_XLS  # noqa: E402


def _fetch(url, dest, expected=None):
    """Resumable download with an HTTP Range request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected and dest.stat().st_size == expected:
        print(f"Already downloaded: {dest}")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "fetalguard-ai-downloader"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if start else "wb") as f:
        if start and r.status != 206:
            f.seek(0)
            f.truncate()
        while block := r.read(1 << 20):
            f.write(block)
            print(f"\r  {f.tell() / 1e6:6.1f} MB", end="", flush=True)
    print()
    if expected and part.stat().st_size != expected:
        raise RuntimeError(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected}; rerun to resume")
    part.replace(dest)
    return dest


def get_uci():
    z = _fetch(uci.UCI_ZIP_URL, UCI_XLS.parent / "cardiotocography.zip")
    with zipfile.ZipFile(z) as f:
        f.extract("CTG.xls", UCI_XLS.parent)
    print(f"UCI: {UCI_XLS}")


def get_ctu():
    _fetch(ctu_uhb.ZIP_URL, CTU_DIR / "ctu-uhb.zip", ctu_uhb.ZIP_BYTES)
    ctu_uhb.extract_zip(CTU_DIR)
    print(f"CTU-UHB: {ctu_uhb.data_dir()}")


def get_jnu():
    sys.path.insert(0, str(ROOT / "ml"))
    import jnu_ctg
    jnu_ctg.download()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["uci", "ctu", "jnu", "all"])
    a = ap.parse_args()
    for name, fn in (("uci", get_uci), ("ctu", get_ctu), ("jnu", get_jnu)):
        if a.which in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
