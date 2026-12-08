import asyncio

import httpx

from verilens.verify import search
from verilens.verify.claims import extract_claims, to_query
from verilens.verify.credibility import domain_of, lookup


def test_domain_of():
    assert domain_of("https://www.bbc.co.uk/news/x") == "bbc.co.uk"
    assert domain_of("apnews.com") == "apnews.com"


def test_lookup_tiers():
    assert lookup("https://www.reuters.com/world/abc").tier == "wire_service"
    assert lookup("https://www.reuters.com/fact-check/xyz").tier == "fact_checker"
    assert lookup("https://edition.cnn.com/2026/01/01/x").tier == "high_credibility"
    assert lookup("https://www.theonion.com/x").tier == "satire"
    assert lookup("https://www.infowars.com/posts/x").tier == "low_credibility"
    assert lookup("https://random-blog.example").tier == "unknown"
    assert lookup("https://www.politifact.com/factchecks/x").name == "PolitiFact"


def test_extract_claims_short_text_is_the_claim():
    assert extract_claims("The Eiffel Tower was sold to a private buyer for $3 billion.") == [
        "The Eiffel Tower was sold to a private buyer for $3 billion."]


def test_extract_claims_article_prefers_title_and_factual_sentences():
    body = ("I think this is interesting. The European Central Bank raised interest rates by 0.25 percent on Thursday, "
            "officials said. What does it mean for you? Analysts expect inflation to fall below 2 percent by 2027. ") * 2
    claims = extract_claims(body * 3, title="ECB raises rates again", max_claims=3)
    assert claims[0] == "ECB raises rates again"
    assert any("European Central Bank" in c for c in claims)
    assert not any(c.endswith("?") for c in claims)


def test_to_query_compacts():
    q = to_query("BREAKING: The WHO said on Monday that the new variant is spreading in 40 countries")
    assert "WHO" in q and len(q.split()) <= 12


RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Fed raises rates - Reuters</title><link>https://news.google.com/rss/articles/abc</link>
<pubDate>Wed, 02 Dec 2026 13:49:09 GMT</pubDate><source url="https://www.reuters.com">Reuters</source></item>
</channel></rss>"""


def test_google_news_parsing_with_mock_transport():
    async def run():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=RSS))
        async with httpx.AsyncClient(transport=transport) as client:
            return await search.google_news(client, "fed rates")

    out = asyncio.run(run())
    assert len(out) == 1
    ev = out[0]
    assert ev.title == "Fed raises rates" and ev.domain == "reuters.com" and ev.tier == "wire_service"


def test_extract_claimreview_jsonld():
    from verilens.verify.rank import extract_claimreview

    html = ('<html><script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"WebPage"},'
            '{"@type":"ClaimReview","claimReviewed":"Bill Gates was arrested","reviewRating":{"@type":"Rating",'
            '"alternateName":"False"}}]}</script></html>')
    assert extract_claimreview(html) == ("Bill Gates was arrested", "False")
    assert extract_claimreview("<html></html>") is None


def test_search_all_drops_relative_redirect_urls(monkeypatch):
    def fake(*rows):
        async def f(*a, **k):
            return [search.Evidence(url=u, title=t, provider="t").finalize() for u, t in rows]
        return f

    monkeypatch.setattr(search, "google_news", fake(("https://apnews.com/article/x", "Real story")))
    monkeypatch.setattr(search, "ddg_news", fake())
    monkeypatch.setattr(search, "ddg_factcheck", fake(("/go/v1/AT7Tg-redirect", "does 5g cause covid19")))
    for name in ("wikipedia", "factcheck_api", "gdelt"):
        monkeypatch.setattr(search, name, fake())
    out = asyncio.run(search.search_all("5g covid", "5G spreads COVID"))
    assert [e.url for e in out] == ["https://apnews.com/article/x"]


def test_satire_sites_have_readable_names():
    assert lookup("https://theonion.com/some-story/").tier == "satire"
    assert lookup("https://theonion.com/some-story/").name == "The Onion"
    assert lookup("https://thefauxy.com/nvidia-ceo-story/").tier == "satire"
