"""Phase 1 - data acquisition.

Downloads / loads every source, stores each as data/interim/<name>.parquet and writes
data/raw/MANIFEST.json with row counts, label balance and checksums. Safe to re-run.

    python scripts/acquire_data.py            # everything
    python scripts/acquire_data.py --only rss # refresh the fresh RSS holdout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime, timezone

from verilens.config import DATA_DIR, RAW_DIR
from verilens.data.sources import fresh, local, remote

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("acquire")

SOURCES = {
    # fake-news corpora (training / in-domain + cross-dataset evaluation)
    "isot": local.load_isot,
    "liar": local.load_liar,
    "welfake": remote.load_welfake,
    "liar2": remote.load_liar2,
    "fakenewsnet": remote.load_fakenewsnet,
    # fresh holdout (never trained on)
    "claimreview": fresh.load_claimreview,
    "rss": fresh.crawl_rss,
    # AI-generated text corpora
    "ai_news": remote.load_ai_news,
    "mage": remote.load_mage,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    interim = DATA_DIR / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_DIR / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for name, fn in SOURCES.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        try:
            df = fn()
        except Exception as e:  # fail soft: record and continue
            log.exception("source %s failed", name)
            manifest[name] = {"status": "failed", "error": str(e)[:300]}
            continue
        out = interim / f"{name}.parquet"
        df.to_parquet(out, index=False)
        label_col = "label" if "label" in df.columns else "ai_label"
        entry = {
            "status": "ok",
            "rows": int(len(df)),
            "label_counts": {str(k): int(v) for k, v in df[label_col].value_counts().items()},
            "sha1": hashlib.sha1(out.read_bytes()).hexdigest(),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
        }
        if "date" in df.columns:
            dates = df["date"][df["date"].astype(str).str.len() >= 4].astype(str)
            if len(dates):
                entry["date_range"] = [dates.min(), dates.max()]
        manifest[name] = entry
        log.info("%-12s %s", name, entry)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("manifest written to %s", manifest_path)


if __name__ == "__main__":
    main()
