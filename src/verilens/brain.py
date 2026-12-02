"""VeriLens brain: orchestrates every model and the live evidence search into one verdict.

    brain = Brain()
    fast = brain.analyze(text, title, url)            # < 1 s: models + signals (no web)
    full = await brain.verify(text, title, url)       # 3-8 s: + fact-check lookup + web evidence + NLI
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import asdict

import numpy as np

from verilens.config import CACHE_DIR, ENABLE_TRANSFORMERS, ENABLE_WEB_VERIFY
from verilens.features.affect import AffectModels, summarize_affect, vader_scores
from verilens.features.clean import split_sentences
from verilens.features.stylometry import clickbait_score, manipulation_score
from verilens.models.meta import ContentAnalyzer
from verilens.verify import llm_judge
from verilens.verify.claims import extract_claims, to_query
from verilens.verify.credibility import lookup
from verilens.verify.factcheck_index import FactCheckIndex
from verilens.verify.fusion import fuse
from verilens.verify.nli import NLIScorer, stance_from_nli
from verilens.verify.rank import best_passages, embed, fetch_many
from verilens.verify.search import Evidence, search_all

log = logging.getLogger(__name__)
MAX_CHARS = 20000


def _cache():
    try:
        import diskcache

        return diskcache.Cache(str(CACHE_DIR / "verdicts"), size_limit=512 * 2**20)
    except Exception:  # noqa: BLE001
        return None


class Brain:
    def __init__(self, use_transformer_signals: bool = ENABLE_TRANSFORMERS):
        self.content = ContentAnalyzer()
        self.affect = AffectModels() if use_transformer_signals else None
        self.ai = None
        if use_transformer_signals:
            from verilens.features.ai_detect import AITextDetector

            self.ai = AITextDetector()
        self.nli = NLIScorer()
        self.fc_index = FactCheckIndex()
        self.cache = _cache()

    # --------------------------------------------------------------------------------- warm-up
    def warmup(self) -> None:
        t = time.time()
        self.analyze("Officials said on Monday that the new bridge will open next year after delays.", "Bridge to open", "")
        if self.fc_index.available:
            self.fc_index.search("warm up")
        self.nli.score([("The bridge opens next year.", "A bridge will open.")])
        log.info("brain warm in %.1fs", time.time() - t)

    # --------------------------------------------------------------------------------- fast path
    def analyze(self, text: str, title: str = "", url: str = "", explain: bool = True) -> dict:
        t0 = time.time()
        text = (text or "")[:MAX_CHARS]
        title = (title or "").strip()
        content = self.content.predict([text], [title], explain=explain)[0]
        style = content["style"]
        full_text = f"{title}. {text}" if title else text
        vader = vader_scores(full_text)
        affect_raw = self.affect.analyze([full_text])[0] if self.affect else {}
        affect = summarize_affect(affect_raw, vader)
        ai = self.ai.predict([text])[0] if (self.ai and len(text.split()) >= 40) else None
        page = lookup(url) if url else None
        signals = {
            "clickbait": clickbait_score(style),
            "manipulation": manipulation_score(style),
            "emotional_intensity": affect["emotional_intensity"],
            "subjectivity": affect["subjectivity"],
            "ai_probability": ai["ai_probability"] if ai else None,
            "ai_reliable": ai["reliable"] if ai else False,
            "ai_flag": ai.get("flag") if ai else False,
        }
        verdict = fuse(content, signals, None, asdict(page) if page else None, text_type=content["text_type"])
        return {
            "stage": "fast",
            "verdict": verdict.verdict,
            "headline": verdict.headline,
            "confidence": verdict.confidence,
            "credibility_score": verdict.credibility_score,
            "decided_by": verdict.decided_by,
            "reasons": verdict.reasons,
            "flags": verdict.flags,
            "content": {"p_fake": content["p_fake"], "components": content["components"],
                        "text_type": content["text_type"]},
            "signals": {**signals, "sentiment": affect["sentiment"], "sentiment_scores": affect["sentiment_scores"],
                        "dominant_emotion": affect["dominant_emotion"], "emotion_scores": affect["emotion_scores"],
                        "political_lean": affect["political_lean"], "vader_compound": vader["vader_compound"],
                        "readability": style["flesch_reading_ease"], "attribution_rate": style["attribution_rate"]},
            "source": asdict(page) if page else None,
            "explanation": content.get("explanation"),
            "highlights": self._highlights(text) if explain else [],
            "latency_ms": int((time.time() - t0) * 1000),
        }

    def _highlights(self, text: str, k: int = 3) -> list[dict]:
        """Sentences the TF-IDF model finds most misinformation-like (cheap, batched)."""
        sents = [s for s in split_sentences(text)[:60] if len(s.split()) >= 6]
        if len(sents) < 2:
            return []
        p_fake = 1 - self.content.classical.predict_proba(sents)
        order = np.argsort(-p_fake)[:k]
        return [{"text": sents[i], "score": float(p_fake[i]), "reason": "misinformation-like phrasing"}
                for i in order if p_fake[i] >= 0.75]

    # --------------------------------------------------------------------------------- evidence path
    async def gather_evidence(self, claims: list[str], page_url: str = "", exclude_factchecks_after: str | None = None,
                              web: bool = True) -> list[dict]:
        page_dom = lookup(page_url).domain if page_url else ""
        evidence: list[Evidence] = []
        claim_of: list[str] = []

        # 1) offline fact-check index
        for c in claims:
            for ev in self.fc_index.search(c, exclude_after=exclude_factchecks_after):
                evidence.append(ev)
                claim_of.append(c)

        # 2) live web search (all claims concurrently)
        if web and ENABLE_WEB_VERIFY:
            results = await asyncio.gather(*(search_all(to_query(c), c) for c in claims))
            for c, group in zip(claims, results, strict=True):
                for ev in group:
                    if page_dom and ev.domain == page_dom:
                        continue  # no self-corroboration
                    if exclude_factchecks_after and ev.kind == "factcheck":
                        continue
                    evidence.append(ev)
                    claim_of.append(c)
        if not evidence:
            return []

        # 3) relevance of each item's title+snippet to its claim
        web_idx = [i for i, e in enumerate(evidence) if e.provider != "claimreview_index"]
        if web_idx:
            texts = [f"{evidence[i].title}. {evidence[i].snippet}"[:600] for i in web_idx]
            vecs = embed(texts + claims)
            cvec = {c: vecs[len(texts) + j] for j, c in enumerate(claims)}
            for j, i in enumerate(web_idx):
                evidence[i].relevance = float(vecs[j] @ cvec[claim_of[i]])
                evidence[i].passage = texts[j]

        keep = [i for i, e in enumerate(evidence) if e.relevance >= 0.35]
        evidence = [evidence[i] for i in keep]
        claim_of = [claim_of[i] for i in keep]

        # 4) deepen: fetch the best trusted articles (best passage) and fact-check pages (embedded ClaimReview rating)
        ranked = sorted(enumerate(evidence), key=lambda x: -x[1].relevance * x[1].credibility)
        fetchable = [i for i, e in ranked if e.tier in ("wire_service", "high_credibility", "fact_checker")
                     and "news.google.com" not in e.url and e.provider != "claimreview_index"][:5]
        if fetchable:
            from verilens.data.sources.fresh import normalise_rating
            from verilens.verify.rank import extract_claimreview

            pages = await fetch_many([evidence[i].url for i in fetchable])
            for i, (body, raw_html) in zip(fetchable, pages, strict=True):
                ev = evidence[i]
                if ev.kind == "factcheck" and not ev.rating:
                    cr = extract_claimreview(raw_html)
                    if cr:
                        ev.rating, ev.rating_label = cr[1], normalise_rating(cr[1])
                        if cr[0]:  # relevance of the claim *they* reviewed to ours
                            v = embed([cr[0], claim_of[i]])
                            ev.relevance = max(ev.relevance, float(v[0] @ v[1]))
                if body and len(body.split()) > 60:
                    passages = best_passages(claim_of[i], body, k=1)
                    if passages and passages[0][1] > ev.relevance - 0.05:
                        ev.passage, ev.relevance = passages[0][0], max(ev.relevance, passages[0][1])

        # 5) NLI stance for the most relevant items
        order = sorted(range(len(evidence)), key=lambda i: -evidence[i].relevance)[:16]
        pairs = [(evidence[i].passage or evidence[i].title, claim_of[i]) for i in order]
        for i, nli in zip(order, self.nli.score(pairs), strict=True):
            ev = evidence[i]
            ev.nli = nli
            ev.stance, ev.stance_score = stance_from_nli(nli, ev.relevance)
            # near-identical headline from a news outlet (not a debunk) also counts as corroboration
            if ev.stance == "unrelated" and ev.kind == "news" and ev.relevance >= 0.78 and nli["contradiction"] < 0.3:
                ev.stance, ev.stance_score = "supports", 0.85 * ev.relevance
        paired = sorted(zip(evidence, claim_of, strict=True),
                        key=lambda ec: (ec[0].stance == "unrelated", -ec[0].relevance * ec[0].credibility))
        return [e.to_dict() | {"claim": c} for e, c in paired][:25]

    async def verify(self, text: str, title: str = "", url: str = "", use_cache: bool = True) -> dict:
        key = "v2:" + hashlib.sha1(f"{url}|{title}|{text[:5000]}".encode()).hexdigest()
        if use_cache and self.cache is not None and key in self.cache:
            out = self.cache[key]
            out["cached"] = True
            return out
        t0 = time.time()
        fast = await asyncio.to_thread(self.analyze, text, title, url)
        claims = extract_claims(text, title, max_claims=2 if len(text.split()) > 60 else 1)
        evidence = await self.gather_evidence(claims, url)
        llm = await llm_judge.judge(claims, evidence) if llm_judge.enabled() else None
        page = lookup(url) if url else None
        verdict = fuse({"p_fake": fast["content"]["p_fake"]}, fast["signals"], evidence,
                       asdict(page) if page else None, llm=llm, text_type=fast["content"]["text_type"])
        out = {
            **fast,
            "stage": "verified",
            "verdict": verdict.verdict,
            "headline": verdict.headline,
            "confidence": verdict.confidence,
            "credibility_score": verdict.credibility_score,
            "decided_by": verdict.decided_by,
            "reasons": verdict.reasons,
            "flags": verdict.flags,
            "claims": claims,
            "evidence": evidence,
            "supporting_sources": verdict.supporting_sources,
            "refuting_sources": verdict.refuting_sources,
            "llm": llm,
            "latency_ms": int((time.time() - t0) * 1000),
            "cached": False,
        }
        if self.cache is not None:
            self.cache.set(key, out, expire=6 * 3600)
        return out
