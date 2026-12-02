"""Fetch the trained VeriLens artefacts (classical model, fine-tuned transformer, meta-model, AI-detector
fuser, fact-check index) from the GitHub release, so you can run the API without retraining.

    python scripts/download_models.py            # download + extract into models/
    python scripts/download_models.py --if-missing
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPO = "DhruvilGalaiya/fake-news-detection"
TAG = "v2.0.0"
ASSET = "verilens-models.tar.gz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-missing", action="store_true")
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    if a.if_missing and (MODELS / "classical" / "model.joblib").exists():
        print("models already present")
        return
    url = f"https://github.com/{REPO}/releases/download/{a.tag}/{ASSET}"
    dest = ROOT / ASSET
    print("downloading", url)
    urllib.request.urlretrieve(url, dest)
    with tarfile.open(dest) as tar:
        tar.extractall(ROOT, filter="data")
    dest.unlink()
    print("extracted into", MODELS)


if __name__ == "__main__":
    main()
