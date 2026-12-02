"""Verdict fusion - the decision layer of the brain.

Order of authority (most to least):
  1. Page is a known satire outlet                       -> SATIRE
  2. A professional fact-check of the same claim exists  -> FALSE / MISLEADING / VERIFIED
  3. Trusted outlets refute the claim (NLI)              -> FALSE / LIKELY_FALSE
  4. Trusted outlets corroborate the claim               -> VERIFIED (2+ independent) / LIKELY_TRUE (1)
  5. No usable evidence -> calibrated content model, adjusted by page-source credibility
     -> LIKELY_FALSE / LIKELY_TRUE / UNVERIFIED
An optional LLM judge can fill in when the evidence is ambiguous but never overrides a fact-check.
Warning flags (AI-generated, clickbait, manipulative/emotional language, opinion) are reported
alongside the verdict - they inform the reader but do not decide truth on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TRUSTED = {"fact_checker", "wire_service", "high_credibility"}

VERDICT_TEXT = {
    "VERIFIED": "Verified — corroborated by trusted sources",
    "LIKELY_TRUE": "Likely true",
    "UNVERIFIED": "Unverified — not enough evidence either way",
    "MISLEADING": "Misleading / missing context",
    "LIKELY_FALSE": "Likely false",
    "FALSE": "False — debunked",
    "SATIRE": "Satire — not meant as factual news",
}
VERDICT_SCORE = {"VERIFIED": 0.92, "LIKELY_TRUE": 0.72, "UNVERIFIED": 0.5, "MISLEADING": 0.3,
                 "LIKELY_FALSE": 0.22, "FALSE": 0.06, "SATIRE": 0.35}


@dataclass
class FusionResult:
    verdict: str
    confidence: float
    credibility_score: int
    headline: str
    reasons: list[str] = field(default_factory=list)
    flags: list[dict] = field(default_factory=list)
    decided_by: str = "content_model"
    supporting_sources: list[str] = field(default_factory=list)
    refuting_sources: list[str] = field(default_factory=list)


def _strength(ev: dict) -> float:
    return float(ev.get("stance_score", 0.0)) * float(ev.get("credibility", 0.5))


def fuse(content: dict, signals: dict, evidence: list[dict] | None, page_source: dict | None = None,
         llm: dict | None = None, text_type: str = "article") -> FusionResult:
    """content: {'p_fake': float}; signals: {'ai_probability', 'ai_reliable', 'clickbait', 'manipulation',
    'emotional_intensity', 'subjectivity'}; evidence: list of Evidence dicts (after NLI);
    page_source: SourceInfo-like dict {'tier', 'name'}."""
    evidence = evidence or []
    reasons: list[str] = []
    page_tier = (page_source or {}).get("tier", "unknown")
    page_name = (page_source or {}).get("name", "")
    flags = _flags(signals, page_tier, page_name)

    def result(verdict, conf, decided_by, sup=None, ref=None):
        conf = float(max(0.05, min(0.99, conf)))
        base = VERDICT_SCORE[verdict]
        score = 0.5 + (base - 0.5) * (0.4 + 0.6 * conf)  # pull toward 50 when unsure
        return FusionResult(verdict, round(conf, 3), int(round(score * 100)), VERDICT_TEXT[verdict], reasons, flags,
                            decided_by, sup or [], ref or [])

    # 1. satire outlet -------------------------------------------------------------------------
    if page_tier == "satire":
        reasons.append(f"{page_name or 'This site'} is a known satire publication.")
        return result("SATIRE", 0.95, "source_reputation")

    # 2. professional fact-checks ------------------------------------------------------------------
    fcs = [e for e in evidence if e.get("kind") == "factcheck" and e.get("rating_label") is not None
           and e.get("relevance", 0) >= 0.70]
    mixed_fcs = [e for e in evidence if e.get("kind") == "factcheck" and e.get("rating") and e.get("rating_label") is None
                 and e.get("relevance", 0) >= 0.75]
    if page_tier == "fact_checker":
        fcs, mixed_fcs = [], []  # the page itself is a fact-check article; its matches are about itself
    if fcs:
        best = max(fcs, key=lambda e: e["relevance"])
        false_votes = [e for e in fcs if e["rating_label"] == 0]
        true_votes = [e for e in fcs if e["rating_label"] == 1]
        if len(false_votes) >= len(true_votes):
            for e in false_votes[:3]:
                reasons.append(f'{e["source_name"]} rated a matching claim "{e["rating"]}".')
            misleading = any(w in best["rating"].lower() for w in ("mislead", "context", "exaggerat", "distort"))
            return result("MISLEADING" if misleading else "FALSE", 0.6 + 0.4 * best["relevance"], "fact_check",
                          ref=[e["source_name"] for e in false_votes])
        for e in true_votes[:3]:
            reasons.append(f'{e["source_name"]} rated a matching claim "{e["rating"]}".')
        return result("VERIFIED", 0.6 + 0.4 * best["relevance"], "fact_check", sup=[e["source_name"] for e in true_votes])
    if mixed_fcs:
        e = max(mixed_fcs, key=lambda x: x["relevance"])
        reasons.append(f'{e["source_name"]} rated a matching claim "{e["rating"]}".')
        return result("MISLEADING", 0.55 + 0.3 * e["relevance"], "fact_check", ref=[e["source_name"]])

    # 3/4. corroboration vs refutation from trusted outlets --------------------------------------------
    # Unrated fact-check articles count only as refutation: their headlines often restate the false claim,
    # so NLI "entailment" with them is not support. Fact-checkers overwhelmingly cover false claims
    # (99% of 2025-26 ClaimReview ratings are false/misleading), so a closely matching fact-check is itself
    # weak evidence against the claim.
    unrated_fc = [e for e in evidence if e.get("kind") == "factcheck" and e.get("rating_label") is None
                  and not e.get("rating") and page_tier != "fact_checker"]
    for e in unrated_fc:
        if e.get("stance") != "refutes" and e.get("relevance", 0) >= 0.72:
            e = dict(e, stance="refutes", stance_score=0.6 * e["relevance"])
        if e.get("stance") == "refutes":
            evidence = evidence + [dict(e, kind="factcheck_article")]
    if any(e.get("kind") == "factcheck_article" for e in evidence):
        names_fc = sorted({e["source_name"] for e in evidence if e.get("kind") == "factcheck_article"})
        reasons.append("Fact-checkers have examined this claim: " + ", ".join(names_fc[:3]) + ".")
    trusted = [e for e in evidence if e.get("tier") in TRUSTED and e.get("kind") != "factcheck"]
    sup_by_dom: dict[str, float] = {}
    ref_by_dom: dict[str, float] = {}
    names: dict[str, str] = {}
    for e in trusted:
        dom = e.get("domain", "")
        names[dom] = e.get("source_name") or dom
        if e.get("stance") == "supports":
            sup_by_dom[dom] = max(sup_by_dom.get(dom, 0.0), _strength(e))
        elif e.get("stance") == "refutes":
            ref_by_dom[dom] = max(ref_by_dom.get(dom, 0.0), _strength(e))
    sup = sum(sorted(sup_by_dom.values(), reverse=True)[:4])
    ref = sum(sorted(ref_by_dom.values(), reverse=True)[:4])
    sup_names = [names[d] for d, _ in sorted(sup_by_dom.items(), key=lambda kv: -kv[1])]
    ref_names = [names[d] for d, _ in sorted(ref_by_dom.items(), key=lambda kv: -kv[1])]

    if ref_by_dom and ref >= 0.5 and ref > 1.5 * sup:
        reasons.append("Contradicted by " + ", ".join(ref_names[:3]) + ".")
        verdict = "FALSE" if (len(ref_by_dom) >= 2 or ref >= 1.2) else "LIKELY_FALSE"
        return result(verdict, min(0.95, 0.5 + ref / 2), "web_evidence", ref=ref_names)
    if len(sup_by_dom) >= 2 and sup >= 0.9 and sup > 1.5 * ref:
        reasons.append("Corroborated by " + ", ".join(sup_names[:4]) + ".")
        return result("VERIFIED", min(0.97, 0.55 + sup / 4), "web_evidence", sup=sup_names)
    if len(sup_by_dom) == 1 and sup >= 0.45 and ref < 0.3:
        reasons.append(f"Reported by {sup_names[0]}; no contradicting coverage found.")
        if content.get("p_fake", 0.5) > 0.85 and text_type == "article":
            reasons.append("However, the writing style strongly resembles known misinformation.")
            return result("UNVERIFIED", 0.5, "web_evidence+content", sup=sup_names)
        return result("LIKELY_TRUE", 0.55 + sup / 3, "web_evidence", sup=sup_names)

    # optional LLM judge for ambiguous evidence --------------------------------------------------
    if llm and llm.get("confidence", 0) >= 0.7 and llm.get("verdict") in ("true", "false", "misleading", "satire"):
        mapping = {"true": "LIKELY_TRUE", "false": "LIKELY_FALSE", "misleading": "MISLEADING", "satire": "SATIRE"}
        reasons.append(f"LLM review of the evidence: {llm.get('rationale', '')}".strip())
        return result(mapping[llm["verdict"]], 0.5 + 0.3 * llm["confidence"], "llm_judge")

    # 5. content model fallback ------------------------------------------------------------------
    p = float(content.get("p_fake", 0.5))
    if text_type == "claim":  # short claims: style models are weak (LIAR-type ~0.65 AUC) -> shrink
        p = 0.5 + (p - 0.5) * 0.6
    if page_tier == "low_credibility":
        p = 1 - (1 - p) * 0.45
        reasons.append(f"{page_name} has a record of publishing false or misleading content.")
    elif page_tier in TRUSTED:
        p = p * 0.35
        reasons.append(f"{page_name} is an established source with editorial standards.")
    if not evidence:
        reasons.append("No independent coverage could be retrieved for this claim.")
    else:
        reasons.append("Search results did not clearly confirm or contradict the main claim.")
    if p >= 0.7:
        reasons.append(f"Language model analysis: {p:.0%} likelihood of misinformation-style content.")
        return result("LIKELY_FALSE", 0.4 + 0.5 * (p - 0.5) * 2, "content_model")
    if p <= 0.3:
        reasons.append(f"Language model analysis: writing resembles credible reporting ({1 - p:.0%}).")
        return result("LIKELY_TRUE" if page_tier in TRUSTED else "UNVERIFIED", 0.35 + 0.4 * (0.5 - p) * 2, "content_model")
    return result("UNVERIFIED", 0.4, "content_model")


def _flags(s: dict, page_tier: str, page_name: str) -> list[dict]:
    flags = []
    ai_hit = s.get("ai_flag") if "ai_flag" in s else (s.get("ai_reliable") and (s.get("ai_probability") or 0) >= 0.8)
    if s.get("ai_probability") is not None and ai_hit:
        flags.append({"type": "ai_generated", "severity": "warn",
                      "text": f"Likely AI-generated text ({s['ai_probability']:.0%}). Detectors can be wrong."})
    if s.get("clickbait", 0) >= 0.6:
        flags.append({"type": "clickbait", "severity": "info", "text": "Sensational / clickbait headline style."})
    if s.get("manipulation", 0) >= 0.6:
        flags.append({"type": "manipulative_language", "severity": "warn",
                      "text": "Loaded or conspiratorial language with little attribution."})
    if s.get("emotional_intensity", 0) >= 0.65:
        flags.append({"type": "emotional", "severity": "info", "text": "Strongly emotional framing (anger / fear)."})
    if s.get("subjectivity") is not None and s["subjectivity"] >= 0.8:
        flags.append({"type": "opinion", "severity": "info", "text": "Highly subjective — reads as opinion, not reporting."})
    if page_tier == "low_credibility":
        flags.append({"type": "low_credibility_source", "severity": "warn",
                      "text": f"{page_name} has a poor fact-checking record."})
    return flags
