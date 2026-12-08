"""Fetch the trained VeriLens artefacts (classical model, fine-tuned transformer, meta-model, AI-detector
fuser, fact-check index) from the GitHub release, so you can run the API without retraining.

    python scripts/download_models.py            # download + extract into models/
    python scripts/download_models.py --if-missing
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import httpx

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
    # httpx ships its own CA bundle (certifi); urllib fails on python.org macOS builds without certificates
    with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30, read=300)) as r, open(dest, "wb") as f:
        r.raise_for_status()
        total, done = int(r.headers.get("content-length", 0)), 0
        for chunk in r.iter_bytes(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    with tarfile.open(dest) as tar:
        tar.extractall(ROOT, filter="data")
    dest.unlink()
    print("extracted into", MODELS)


if __name__ == "__main__":
    main()
