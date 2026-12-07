"""Free evidence retrieval. No API keys required; optional keyed sources switch on automatically.

Sources (queried concurrently, each with its own timeout, failures are ignored):
  * Google News RSS search          - headlines + publisher domain, very fresh
  * DuckDuckGo news / web (ddgs)    - real article URLs with snippets; also "<claim> fact check"
  * Wikipedia search + summaries    - background facts about entities / events
  * Local ClaimReview index         - thousands of published fact-checks (see factcheck_index.py)
  * Google Fact Check Tools API     - only if FACTCHECK_API_KEY is set (free key)
  * GDELT DOC 2.0                   - optional (VERILENS_ENABLE_GDELT=1); free but often slow
"""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
from dataclasses import asdict, dataclass, field

import feedparser
import httpx

from verilens.config import FACTCHECK_API_KEY, HTTP_TIMEOUT, USER_AGENT
from verilens.verify.credibility import domain_of, lookup

log = logging.getLogger(__name__)
WIKI_UA = "VeriLens/2.0 (https://github.com/DhruvilGalaiya/fake-news-detection; research use)"
_TAG = re.compile(r"<[^>]+>")


@dataclass
class Evidence:
    url: str
    title: str
    snippet: str = ""
    source_name: str = ""
    domain: str = ""
    published: str = ""
    kind: str = "news"            # news | factcheck | encyclopedia
    provider: str = ""            # which search backend found it
    rating: str = ""              # fact-check textual rating, if any
    rating_label: int | None = None  # 1 true, 0 false, None mixed/unknown
    tier: str = "unknown"
    credibility: float = 0.5
    # filled later by ranking / NLI
    relevance: float = 0.0
    passage: str = ""
    stance: str = "unrelated"     # supports | refutes | unrelated
    stance_score: float = 0.0
    nli: dict = field(default_factory=dict)

    def finalize(self) -> Evidence:
        # aggregator links (news.google.com/...) don't reveal the publisher: trust the explicit domain then
        url_dom = domain_of(self.url) if self.url else ""
        info = lookup(self.url if (self.url and (not self.domain or url_dom == self.domain)) else self.domain)
        self.domain = self.domain or info.domain
        self.tier, self.credibility = info.tier, info.score
        self.source_name = self.source_name or info.name
        if info.tier == "fact_checker" and self.kind == "news":
            self.kind = "factcheck"
        self.title = html.unescape(_TAG.sub("", self.title or "")).strip()
        self.snippet = html.unescape(_TAG.sub("", self.snippet or "")).strip()
        return self

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------- sources
async def google_news(client: httpx.AsyncClient, query: str, n: int = 12) -> list[Evidence]:
    r = await client.get("https://news.google.com/rss/search",
                         params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    fp = feedparser.parse(r.text)
    out = []
    for e in fp.entries[:n]:
        src = e.get("source") or {}
        title = e.get("title", "")
        name = src.get("title", "")
        if name and title.endswith(" - " + name):
            title = title[: -len(name) - 3]
        dom = domain_of(src.get("href", ""))
        out.append(Evidence(url=e.get("link", ""), title=title, snippet=title, source_name=name, domain=dom,
                            published=e.get("published", ""), provider="google_news").finalize())
    return out


def _ddg_news_sync(query: str, n: int) -> list[dict]:
    from ddgs import DDGS

    return list(DDGS(timeout=HTTP_TIMEOUT).news(query, max_results=n) or [])


def _ddg_text_sync(query: str, n: int) -> list[dict]:
    from ddgs import DDGS

    return list(DDGS(timeout=HTTP_TIMEOUT).text(query, max_results=n) or [])


async def ddg_news(query: str, n: int = 10) -> list[Evidence]:
    rows = await asyncio.to_thread(_ddg_news_sync, query, n)
    return [Evidence(url=r.get("url", ""), title=r.get("title", ""), snippet=r.get("body", ""),
                     source_name=r.get("source", "").split(" · ")[0], published=r.get("date", ""),
                     provider="ddg_news").finalize() for r in rows]


async def ddg_factcheck(query: str, n: int = 8) -> list[Evidence]:
    rows = await asyncio.to_thread(_ddg_text_sync, f"{query} fact check", n)
    return [Evidence(url=r.get("href", ""), title=r.get("title", ""), snippet=r.get("body", ""),
                     provider="ddg_web").finalize() for r in rows]


async def wikipedia(client: httpx.AsyncClient, query: str, n: int = 3) -> list[Evidence]:
    r = await client.get("https://en.wikipedia.org/w/api.php", headers={"User-Agent": WIKI_UA},
                         params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                                 "srlimit": n, "srprop": "snippet|timestamp"})
    out = []
    for s in r.json().get("query", {}).get("search", []):
        title = s["title"]
        out.append(Evidence(url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}", title=title,
                            snippet=s.get("snippet", ""), source_name="Wikipedia", kind="encyclopedia",
                            published=s.get("timestamp", ""), provider="wikipedia").finalize())
    # richer text for the top hit
    if out:
        try:
            t = out[0].title.replace(" ", "_")
            s = await client.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{t}", headers={"User-Agent": WIKI_UA})
            if s.status_code == 200:
                out[0].snippet = s.json().get("extract", out[0].snippet)
        except Exception:  # noqa: BLE001
            pass
    return out


async def factcheck_api(client: httpx.AsyncClient, query: str, n: int = 6) -> list[Evidence]:
    if not FACTCHECK_API_KEY:
        return []
    from verilens.data.sources.fresh import normalise_rating

    r = await client.get("https://factchecktools.googleapis.com/v1alpha1/claims:search",
                         params={"query": query[:200], "key": FACTCHECK_API_KEY, "languageCode": "en", "pageSize": n})
    out = []
    for c in r.json().get("claims", []):
        for rev in c.get("claimReview", [])[:1]:
            rating = rev.get("textualRating", "")
            out.append(Evidence(url=rev.get("url", ""), title=c.get("text", ""), snippet=rev.get("title", ""),
                                source_name=(rev.get("publisher") or {}).get("name", ""), kind="factcheck",
                                published=rev.get("reviewDate", ""), rating=rating,
                                rating_label=normalise_rating(rating), provider="factcheck_api").finalize())
    return out


async def gdelt(client: httpx.AsyncClient, query: str, n: int = 10) -> list[Evidence]:
    if os.getenv("VERILENS_ENABLE_GDELT", "0") != "1":
        return []
    r = await client.get("https://api.gdeltproject.org/api/v2/doc/doc",
                         params={"query": query, "mode": "artlist", "format": "json", "maxrecords": n,
                                 "timespan": "6months", "sourcelang": "english"})
    arts = r.json().get("articles", []) if r.text.strip().startswith("{") else []
    return [Evidence(url=a["url"], title=a.get("title", ""), snippet=a.get("title", ""), domain=a.get("domain", ""),
                     published=a.get("seendate", ""), provider="gdelt").finalize() for a in arts]


# ------------------------------------------------------------------------------------------- orchestrator
async def _guard(coro, name: str, timeout: float):
    try:
        return await asyncio.wait_for(coro, timeout)
    except Exception as e:  # noqa: BLE001
        log.info("search source %s failed: %s", name, type(e).__name__)
        return []


async def search_all(query: str, claim: str, timeout: float = HTTP_TIMEOUT + 2) -> list[Evidence]:
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
        tasks = [
            _guard(google_news(client, query), "google_news", timeout),
            _guard(ddg_news(query), "ddg_news", timeout),
            _guard(ddg_factcheck(query), "ddg_factcheck", timeout),
            _guard(wikipedia(client, query), "wikipedia", timeout),
            _guard(factcheck_api(client, claim), "factcheck_api", timeout),
            _guard(gdelt(client, query), "gdelt", timeout),
        ]
        results = await asyncio.gather(*tasks)
    seen, out = set(), []
    for ev in (e for group in results for e in group):
        key = (ev.domain, re.sub(r"\W", "", ev.title.lower())[:80])
        # drop relative/redirect links (e.g. DDG '/go/v1/...'): no verifiable source, broken in the extension
        if ev.url.startswith(("http://", "https://")) and key not in seen:
            seen.add(key)
            out.append(ev)
    return out
