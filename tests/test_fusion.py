from verilens.verify.fusion import fuse

SIG = {"ai_probability": 0.1, "ai_reliable": True, "clickbait": 0.1, "manipulation": 0.1, "emotional_intensity": 0.1,
       "subjectivity": 0.2}


def ev(**kw):
    base = {"kind": "news", "tier": "high_credibility", "credibility": 0.85, "domain": "bbc.com", "source_name": "BBC",
            "stance": "unrelated", "stance_score": 0.0, "relevance": 0.8, "rating": "", "rating_label": None}
    base.update(kw)
    return base


def test_satire_source_wins():
    r = fuse({"p_fake": 0.1}, SIG, [], {"tier": "satire", "name": "The Onion"})
    assert r.verdict == "SATIRE"


def test_fact_check_false():
    e = ev(kind="factcheck", tier="fact_checker", credibility=0.95, source_name="PolitiFact", domain="politifact.com",
           rating="Pants on Fire", rating_label=0, relevance=0.86)
    r = fuse({"p_fake": 0.2}, SIG, [e])
    assert r.verdict == "FALSE" and r.decided_by == "fact_check" and "PolitiFact" in r.refuting_sources


def test_fact_check_misleading_rating():
    e = ev(kind="factcheck", tier="fact_checker", rating="Missing context", rating_label=0, relevance=0.9,
           source_name="AFP Fact Check")
    assert fuse({"p_fake": 0.5}, SIG, [e]).verdict == "MISLEADING"


def test_two_trusted_sources_verify():
    evs = [ev(stance="supports", stance_score=0.9),
           ev(domain="reuters.com", source_name="Reuters", tier="wire_service", credibility=0.95, stance="supports", stance_score=0.85)]
    r = fuse({"p_fake": 0.6}, SIG, evs)
    assert r.verdict == "VERIFIED" and set(r.supporting_sources) == {"BBC", "Reuters"}
    assert r.credibility_score > 75


def test_trusted_refutation():
    evs = [ev(stance="refutes", stance_score=0.9), ev(domain="apnews.com", source_name="AP News", tier="wire_service",
                                                       credibility=0.95, stance="refutes", stance_score=0.8)]
    r = fuse({"p_fake": 0.3}, SIG, evs)
    assert r.verdict == "FALSE" and r.credibility_score < 25


def test_single_source_likely_true():
    assert fuse({"p_fake": 0.4}, SIG, [ev(stance="supports", stance_score=0.8)]).verdict == "LIKELY_TRUE"


def test_untrusted_support_does_not_verify():
    evs = [ev(tier="unknown", credibility=0.5, domain=f"blog{i}.com", stance="supports", stance_score=0.9) for i in range(3)]
    assert fuse({"p_fake": 0.5}, SIG, evs).verdict == "UNVERIFIED"


def test_content_fallback_and_source_priors():
    assert fuse({"p_fake": 0.95}, SIG, None).verdict == "LIKELY_FALSE"
    assert fuse({"p_fake": 0.5}, SIG, None, {"tier": "low_credibility", "name": "X"}).verdict == "LIKELY_FALSE"
    assert fuse({"p_fake": 0.4}, SIG, None, {"tier": "wire_service", "name": "Reuters"}).verdict == "LIKELY_TRUE"
    # short claims are shrunk toward uncertainty
    assert fuse({"p_fake": 0.8}, SIG, None, text_type="claim").verdict == "UNVERIFIED"


def test_flags():
    s = dict(SIG, ai_probability=0.95, clickbait=0.9, manipulation=0.8)
    types = {f["type"] for f in fuse({"p_fake": 0.5}, s, None).flags}
    assert {"ai_generated", "clickbait", "manipulative_language"} <= types


def test_llm_used_only_when_evidence_ambiguous():
    llm = {"verdict": "false", "confidence": 0.9, "rationale": "Evidence [1] contradicts it."}
    assert fuse({"p_fake": 0.5}, SIG, [], llm=llm).verdict == "LIKELY_FALSE"
    e = ev(kind="factcheck", tier="fact_checker", rating="True", rating_label=1, relevance=0.9)
    assert fuse({"p_fake": 0.5}, SIG, [e], llm=llm).verdict == "VERIFIED"


def test_unrated_factcheck_article_counts_only_against():
    fc = ev(kind="factcheck", tier="fact_checker", credibility=0.95, source_name="Snopes", domain="snopes.com",
            stance="supports", stance_score=0.9, relevance=0.9)
    r = fuse({"p_fake": 0.5}, SIG, [fc])
    assert r.verdict in ("LIKELY_FALSE", "FALSE") and "Snopes" in r.refuting_sources
    assert any("Fact-checkers have examined" in x for x in r.reasons)


def test_unrated_factcheck_plus_two_supports_still_verified():
    fc = ev(kind="factcheck", tier="fact_checker", source_name="Snopes", domain="snopes.com", relevance=0.73)
    sup = [ev(stance="supports", stance_score=0.95), ev(domain="apnews.com", source_name="AP", tier="wire_service",
                                                       credibility=0.95, stance="supports", stance_score=0.95)]
    assert fuse({"p_fake": 0.5}, SIG, [fc] + sup).verdict == "VERIFIED"
