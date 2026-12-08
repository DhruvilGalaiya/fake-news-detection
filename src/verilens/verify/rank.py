"""Sentence embeddings for relevance ranking (all-MiniLM-L6-v2, 90 MB) + article fetching."""

from __future__ import annotations

import asyncio
import logging
import threading
from functools import lru_cache

import httpx
import numpy as np

from verilens.config import HTTP_TIMEOUT, USER_AGENT, device, gpu_exclusive
from verilens.features.clean import split_sentences

log = logging.getLogger(__name__)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_lock = threading.Lock()


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer

    with _lock:
        return SentenceTransformer(EMBED_MODEL, device=device())




@gpu_exclusive
def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def best_passages(claim: str, text: str, k: int = 2, window: int = 2) -> list[tuple[str, float]]:
    """Slide a window of `window` sentences over the document and return the k most similar."""
    sents = split_sentences(text)[:120]
    if not sents:
        return []
    chunks = [" ".join(sents[i : i + window]) for i in range(0, max(1, len(sents) - window + 1))]
    vecs = embed([claim] + chunks)
    sims = vecs[1:] @ vecs[0]
    order = np.argsort(-sims)[:k]
    return [(chunks[i], float(sims[i])) for i in order]


def extract_claimreview(html: str) -> tuple[str, str] | None:
    """Most fact-check pages embed schema.org ClaimReview JSON-LD: return (claimReviewed, rating)."""
    import json
    import re

    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html or "", re.S | re.I):
        try:
            data = json.loads(block.strip())
        except ValueError:
            continue
        stack = [data]
        while stack:
            o = stack.pop()
            if isinstance(o, list):
                stack.extend(o)
            elif isinstance(o, dict):
                t = o.get("@type")
                if t == "ClaimReview" or (isinstance(t, list) and "ClaimReview" in t):
                    rating = o.get("reviewRating") or {}
                    text = rating.get("alternateName") or rating.get("name") or ""
                    if text:
                        return (o.get("claimReviewed") or "")[:500], str(text)[:80]
                stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
    return None


async def fetch_page(client: httpx.AsyncClient, url: str) -> tuple[str, str]:
    """Return (main text, raw html)."""
    import trafilatura

    try:
        r = await client.get(url)
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return "", ""
        return trafilatura.extract(r.text, include_comments=False, include_tables=False) or "", r.text
    except Exception:  # noqa: BLE001
        return "", ""


async def fetch_many(urls: list[str], timeout: float = HTTP_TIMEOUT) -> list[tuple[str, str]]:
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
        async def one(u):
            try:
                return await asyncio.wait_for(fetch_page(client, u), timeout + 1)
            except Exception:  # noqa: BLE001
                return "", ""
        return await asyncio.gather(*(one(u) for u in urls))
