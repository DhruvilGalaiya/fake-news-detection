"""Check-worthy claim extraction + search-query construction.

A sentence is check-worthy when it asserts something verifiable: named entities, numbers, dates,
reporting / event verbs - and is not a question, quote attribution fragment or first-person opinion.
spaCy NER is used when installed (en_core_web_sm); otherwise a capitalisation heuristic.
"""

from __future__ import annotations

import re
from functools import lru_cache

from verilens.features.clean import split_sentences

EVENT_VERBS = re.compile(
    r"\b(is|are|was|were|will|has|have|had|says?|said|claims?|announced?|banned?|approved?|died|killed|"
    r"arrested|signed|passed|won|lost|launched|confirmed|revealed|found|shows?|caused?|cure[sd]?|"
    r"increased?|decreased?|rose|fell|declared?|ordered?|resigned?|elected|invaded?|attacked?|"
    r"discovered|leaked|admitted|denied|charged|sued|fined|raised|cut)\b", re.I)
OPINION = re.compile(r"^\s*(i think|i believe|in my opinion|we need|let'?s|imagine|why |how |what |subscribe|sign up|click)", re.I)
NUMBER = re.compile(r"\b\d[\d,.]*\s*(%|percent|million|billion|thousand|crore|lakh)?\b", re.I)
STOP = set("""a an the of to in on for and or but is are was were be been being with by at from as that this these those it its
into about over after before than then so such not no can could would should may might will just also very more most
says said say according report reports reported new news breaking watch video update live""".split())


@lru_cache(maxsize=1)
def _nlp():
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["lemmatizer"])
    except Exception:  # noqa: BLE001 - spaCy model is optional
        return None


def _entities(sent: str) -> list[str]:
    nlp = _nlp()
    if nlp is not None:
        doc = nlp(sent)
        return [e.text for e in doc.ents if e.label_ in {"PERSON", "ORG", "GPE", "NORP", "EVENT", "LAW", "LOC",
                                                       "PRODUCT", "FAC", "DATE", "MONEY", "PERCENT", "QUANTITY"}]
    # heuristic: capitalised word runs that are not sentence-initial
    words = sent.split()
    ents, cur = [], []
    for i, w in enumerate(words):
        clean = w.strip(".,;:!?\"'()")
        if i > 0 and clean[:1].isupper() and clean.lower() not in STOP:
            cur.append(clean)
        else:
            if cur:
                ents.append(" ".join(cur))
            cur = []
    if cur:
        ents.append(" ".join(cur))
    return ents


def checkworthiness(sent: str) -> float:
    n = len(sent.split())
    if n < 6 or n > 60 or sent.strip().endswith("?") or OPINION.search(sent):
        return 0.0
    ents = _entities(sent)
    score = 1.0 * min(len(ents), 4) + 0.8 * bool(NUMBER.search(sent)) + 0.8 * bool(EVENT_VERBS.search(sent))
    score += 0.5 if 10 <= n <= 35 else 0.0
    score -= 0.8 if sent.count('"') >= 2 and n < 12 else 0.0
    return score


def extract_claims(text: str, title: str = "", max_claims: int = 3) -> list[str]:
    text = (text or "").strip()
    title = (title or "").strip()
    if len(text.split()) <= 45 and not title:  # a post / headline / claim: the whole thing is the claim
        return [re.sub(r"\s+", " ", text)[:400]]
    cands = []
    if title and len(title.split()) >= 4:
        cands.append((10.0, title))  # the headline is the article's main claim
    sents = split_sentences(text[:6000])
    for i, s in enumerate(sents[:40]):
        w = checkworthiness(s)
        if w > 0:
            cands.append((w + (1.0 if i < 3 else 0.0), s))  # lead sentences matter more
    cands.sort(key=lambda c: -c[0])
    out, seen = [], set()
    for _, s in cands:
        key = re.sub(r"\W", "", s.lower())[:60]
        if key not in seen:
            out.append(s[:400])
            seen.add(key)
        if len(out) >= max_claims:
            break
    return out or [text[:300]]


def to_query(claim: str, max_terms: int = 12) -> str:
    """Compact keyword query: entities first, then content words."""
    ents = _entities(claim)
    words = [w.strip(".,;:!?\"'()“”‘’") for w in claim.split()]
    content = [w for w in words if w and w.lower() not in STOP and len(w) > 2]
    terms, seen = [], set()
    for t in ents + content:
        k = t.lower()
        if k not in seen and not any(k in s for s in seen if " " in s):
            terms.append(t)
            seen.add(k)
    return " ".join(terms[:max_terms])
