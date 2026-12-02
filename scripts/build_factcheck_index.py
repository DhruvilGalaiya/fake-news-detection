"""Build / refresh the offline fact-check index from the public ClaimReview feed.

    python scripts/build_factcheck_index.py            # uses data/raw/claimreview/data.json
    python scripts/build_factcheck_index.py --refresh  # re-download the latest feed first
"""

import argparse
import logging

from verilens.config import RAW_DIR
from verilens.data.sources.fresh import CLAIMREVIEW_URL
from verilens.data.sources.remote import download
from verilens.verify.factcheck_index import build_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--since", default="2018-01-01")
    a = ap.parse_args()
    dest = RAW_DIR / "claimreview" / "data.json"
    if a.refresh and dest.exists():
        dest.unlink()
    download(CLAIMREVIEW_URL, dest)
    print("indexed", build_index(a.since), "fact-checks")
