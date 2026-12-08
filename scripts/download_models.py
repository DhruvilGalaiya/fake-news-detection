"""Fetch the trained VeriLens artefacts (classical model, fine-tuned transformer, meta-model, AI-detector
fuser, fact-check index) from the GitHub release, so you can run the API without retraining.

    python scripts/download_models.py            # download + extract into models/
    python scripts/download_models.py --if-missing
"""

from __future__ import annotations

import argparse
import tarfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPO = "DhruvilGalaiya/fake-news-detection"
TAG = "v2.0.0"
ASSET = "verilens-models.tar.gz"


def download(url: str, dest: Path, attempts: int = 20) -> None:
    """Resumable download: servers drop long slow transfers, so continue with HTTP Range requests.

    httpx ships its own CA bundle (certifi); urllib fails on python.org macOS builds without certificates.
    """
    total = 0
    for attempt in range(1, attempts + 1):
        done = dest.stat().st_size if dest.exists() else 0
        if total and done >= total:
            break
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with httpx.stream("GET", url, headers=headers, follow_redirects=True,
                              timeout=httpx.Timeout(30, read=120)) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                if done and r.status_code != 206:  # server ignored Range: start over
                    done = 0
                total = done + int(r.headers.get("content-length", 0))
                with open(dest, "ab" if done else "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
            if done >= total:
                break
        except httpx.HTTPError as e:
            print(f"\n  connection dropped ({type(e).__name__}); resuming (attempt {attempt}/{attempts})")
            time.sleep(min(30, 2 * attempt))
    else:
        raise SystemExit("download failed after repeated retries; rerun the script to resume")
    print()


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
    download(url, dest)
    with tarfile.open(dest) as tar:
        tar.extractall(ROOT, filter="data")
    dest.unlink()
    print("extracted into", MODELS)


if __name__ == "__main__":
    main()
