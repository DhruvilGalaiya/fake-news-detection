"""Offline semantic index over published fact-checks (Google Data Commons ClaimReview feed).

Free, no key, refreshed with ``python scripts/build_factcheck_index.py``. Lets the brain answer
"has a professional fact-checker already rated this claim?" in milliseconds, before any web search.
"""

from __future__ import annotations

import json
import logging
import threading

import numpy as np
import pandas as pd

from verilens.config import MODELS_DIR, RAW_DIR
from verilens.verify.credibility import lookup
from verilens.verify.search import Evidence

log = logging.getLogger(__name__)
INDEX_DIR = MODELS_DIR / "factcheck_index"


def build_index(since: str = "2018-01-01") -> int:
    from verilens.data.sources.fresh import normalise_rating
    from verilens.verify.rank import embed

    feed = json.loads((RAW_DIR / "claimreview" / "data.json").read_text())
    rows = []
    for el in feed.get("dataFeedElement", []):
        for cr in el.get("item", []) or []:
            claim = (cr.get("claimReviewed") or "").strip()
            date = (cr.get("datePublished") or "")[:10]
            if len(claim) < 15 or date < since:
                continue
            if sum(c.isascii() for c in claim) / len(claim) < 0.95:
                continue
            rating = cr.get("reviewRating") or {}
            rtext = (rating.get("alternateName") or rating.get("name") or "").strip()
            author = cr.get("author") or {}
            if isinstance(author, list):
                author = author[0] if author else {}
            rows.append({"claim": claim[:500], "rating": rtext[:80], "rating_label": normalise_rating(rtext),
                         "url": cr.get("url") or el.get("url") or "", "publisher": (author.get("name") or "")[:80],
                         "date": date})
    df = pd.DataFrame(rows).drop_duplicates(["claim", "publisher"]).reset_index(drop=True)
    df["rating_label"] = df["rating_label"].astype("Int64")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    emb = embed(df["claim"].tolist()).astype(np.float16)
    np.save(INDEX_DIR / "emb.npy", emb)
    df.to_parquet(INDEX_DIR / "claims.parquet", index=False)
    log.info("fact-check index: %d claims", len(df))
    return len(df)


class FactCheckIndex:
    def __init__(self):
        self._df = self._emb = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return (INDEX_DIR / "emb.npy").exists()

    def _load(self):
        if self._df is None:
            with self._lock:
                if self._df is None:
                    self._df = pd.read_parquet(INDEX_DIR / "claims.parquet")
                    self._emb = np.load(INDEX_DIR / "emb.npy").astype(np.float32)
        return self._df, self._emb

    def search(self, claim: str, k: int = 3, min_sim: float = 0.62, exclude_after: str | None = None) -> list[Evidence]:
        from verilens.verify.rank import embed

        if not self.available:
            return []
        df, emb = self._load()
        q = embed([claim])[0]
        sims = emb @ q
        order = np.argsort(-sims)[: k * 4]
        out = []
        for i in order:
            if sims[i] < min_sim:
                break
            r = df.iloc[i]
            if exclude_after and r["date"] >= exclude_after:
                continue
            info = lookup(r["url"])
            ev = Evidence(url=r["url"], title=r["claim"], snippet=f'Rated "{r["rating"]}" by {r["publisher"]}',
                          source_name=r["publisher"] or info.name, published=r["date"], kind="factcheck",
                          provider="claimreview_index", rating=r["rating"],
                          rating_label=None if pd.isna(r["rating_label"]) else int(r["rating_label"])).finalize()
            ev.tier, ev.credibility = "fact_checker", 0.95  # all ClaimReview publishers are verified fact-checkers
            ev.relevance = float(sims[i])
            ev.passage = r["claim"]
            out.append(ev)
            if len(out) >= k:
                break
        return out
