"""Source credibility lookup from configs/trusted_domains.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlparse

import yaml

from verilens.config import CONFIGS_DIR

TIER_SCORE = {
    "fact_checker": 0.95,
    "wire_service": 0.95,
    "high_credibility": 0.85,
    "unknown": 0.5,
    "satire": 0.3,
    "low_credibility": 0.1,
}
_YAML_KEYS = {
    "fact_checkers": "fact_checker",
    "wire_services": "wire_service",
    "high_credibility": "high_credibility",
    "satire": "satire",
    "low_credibility": "low_credibility",
}
PRETTY = {
    "theonion.com": "The Onion", "babylonbee.com": "The Babylon Bee", "thefauxy.com": "The Fauxy",
    "fakingnews.com": "Faking News", "thebeaverton.com": "The Beaverton", "thedailymash.co.uk": "The Daily Mash",
    "reuters.com": "Reuters", "apnews.com": "AP News", "bbc.com": "BBC", "bbc.co.uk": "BBC", "npr.org": "NPR",
    "nytimes.com": "The New York Times", "washingtonpost.com": "The Washington Post", "theguardian.com": "The Guardian",
    "politifact.com": "PolitiFact", "snopes.com": "Snopes", "factcheck.org": "FactCheck.org", "fullfact.org": "Full Fact",
    "factcheck.afp.com": "AFP Fact Check", "aljazeera.com": "Al Jazeera", "cnn.com": "CNN", "wikipedia.org": "Wikipedia",
    "thehindu.com": "The Hindu", "ndtv.com": "NDTV", "bloomberg.com": "Bloomberg", "wsj.com": "The Wall Street Journal",
    "cbsnews.com": "CBS News", "nbcnews.com": "NBC News", "abcnews.go.com": "ABC News", "usatoday.com": "USA Today",
    "leadstories.com": "Lead Stories", "boomlive.in": "BOOM", "altnews.in": "Alt News", "who.int": "WHO", "cdc.gov": "CDC",
}


@dataclass(frozen=True)
class SourceInfo:
    domain: str
    tier: str
    score: float
    name: str

    @property
    def trusted(self) -> bool:
        return self.tier in ("fact_checker", "wire_service", "high_credibility")


@lru_cache(maxsize=1)
def _entries() -> list[tuple[str, str]]:
    data = yaml.safe_load((CONFIGS_DIR / "trusted_domains.yaml").read_text())
    entries = []
    for key, tier in _YAML_KEYS.items():
        for d in data.get(key, []) or []:
            entries.append((d.lower().strip(), tier))
    # longest (most specific, e.g. path-qualified fact-check desks) first
    return sorted(entries, key=lambda e: -len(e[0]))


def domain_of(url_or_domain: str) -> str:
    s = (url_or_domain or "").strip().lower()
    if "://" not in s:
        s = "http://" + s
    p = urlparse(s)
    host = p.netloc.split(":")[0]
    return host[4:] if host.startswith("www.") else host


def lookup(url_or_domain: str) -> SourceInfo:
    s = (url_or_domain or "").lower()
    host = domain_of(s)
    path = urlparse(s if "://" in s else "http://" + s).path
    full = host + path
    for entry, tier in _entries():
        if "/" in entry:
            if full.startswith(entry) or full.startswith("www." + entry):
                return SourceInfo(entry.split("/")[0], tier, TIER_SCORE[tier], _name(entry.split("/")[0], tier))
        elif host == entry or host.endswith("." + entry):
            return SourceInfo(entry, tier, TIER_SCORE[tier], _name(entry, tier))
    return SourceInfo(host, "unknown", TIER_SCORE["unknown"], _name(host, "unknown"))


def _name(domain: str, tier: str) -> str:
    if domain in PRETTY:
        return PRETTY[domain]
    base = domain.split(".")[0] if domain else "unknown"
    return base.capitalize() if tier != "unknown" else domain
