"""Phase 2 entry point: python scripts/build_dataset.py"""

import json
import logging

from verilens.data.build import build

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

if __name__ == "__main__":
    report = build()
    print(json.dumps(report["stages"], indent=2))
