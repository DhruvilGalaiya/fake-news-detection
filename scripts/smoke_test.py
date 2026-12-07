"""Live end-to-end smoke test of the running API (make serve first). Writes reports/SMOKE_TESTS.md.

    python scripts/smoke_test.py [--base http://127.0.0.1:8000]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from urllib.parse import urlparse

import feedparser
import httpx

AI_TEXT = (
    "In a groundbreaking development that has sent shockwaves through the scientific community, researchers at a "
    "leading university have reportedly discovered that drinking three cups of lemon water every morning can completely "
    "reverse the effects of aging. According to the study, participants who followed this simple routine for just two "
    "weeks experienced a remarkable transformation, with many reporting that they looked and felt up to fifteen years "
    "younger. Experts believe that the unique combination of citrus compounds activates dormant cellular pathways, "
    "effectively rejuvenating the body from within. Furthermore, the findings suggest that this approach could "
    "revolutionize the way we think about health and longevity. While further research is needed, the implications "
    "are truly profound, and many are already calling it the most significant health discovery of the decade. "
    "Ultimately, this serves as a powerful reminder that sometimes the simplest solutions are the most effective."
)


def rss(url: str):
    r = httpx.get(url, follow_redirects=True, timeout=20, headers={"User-Agent": "Mozilla/5.0 (VeriLens smoke test)"})
    return feedparser.parse(r.content)


def cases() -> list[dict]:
    out = []
    feed = rss("https://feeds.bbci.co.uk/news/world/rss.xml")
    if feed.entries:
        e = feed.entries[0]
        out.append({"name": "Fresh real headline (BBC World RSS, today)", "expect": "VERIFIED / LIKELY_TRUE",
                    "req": {"text": e.title + ". " + re.sub("<[^>]+>", "", e.get("summary", "")), "title": e.title}})
    out.append({"name": "Known debunked claim", "expect": "FALSE / MISLEADING",
                "req": {"text": "5G mobile networks spread the coronavirus that causes COVID-19."}})
    onion = rss("https://theonion.com/feed/")
    ent = next((x for x in onion.entries if x.get("link", "").count("/") > 3), None)
    if ent:
        out.append({"name": "Satire (The Onion article URL)", "expect": "SATIRE",
                    "req": {"text": ent.title + ". " + re.sub("<[^>]+>", "", ent.get("summary", ""))[:1500],
                            "title": ent.title, "url": ent.link}})
    out.append({"name": "AI-written fabricated health story", "expect": "AI flag + not verified",
                "req": {"text": AI_TEXT, "title": "Lemon water reverses aging, study finds"}})
    return out


def main(base: str) -> None:
    rows = []
    with httpx.Client(timeout=120) as c:
        for k in cases():
            t = time.time()
            r = c.post(f"{base}/verify", json=k["req"]).json()
            dt = time.time() - t
            ev = [f"{e.get('source_name') or e.get('domain') or urlparse(e.get('url', '')).netloc} ({e.get('rating') or e.get('stance')})" for e in r.get("evidence", [])[:3]]
            flags = [f.get("label") or f.get("type") or f.get("name") for f in r.get("flags", [])]
            rows.append({**k, "verdict": r.get("verdict"), "headline": r.get("headline"), "seconds": round(dt, 1),
                         "evidence": ev, "flags": flags, "ai_probability": (r.get("signals") or {}).get("ai_probability"),
                         "ai_flag": (r.get("signals") or {}).get("ai_flag"), "decided_by": r.get("decided_by")})
            print(json.dumps(rows[-1], default=str)[:600])
    md = ["# Live smoke tests", "", f"Run {time.strftime('%Y-%m-%d %H:%M')} against the local API.", "",
          "| Case | Expected | Verdict | Flags | Top evidence | Time |", "|---|---|---|---|---|---|"]
    for r in rows:
        ai = f"AI {r['ai_probability']:.2f}" if isinstance(r.get("ai_probability"), float) else ""
        fl = ", ".join([str(x) for x in r["flags"]] + ([ai + (" (flagged)" if r.get("ai_flag") else "")] if ai else []))
        md.append(f"| {r['name']} | {r['expect']} | **{r['verdict']}** | {fl or '-'} | "
                  f"{'; '.join(r['evidence']) or '-'} | {r['seconds']} s |")
    md += ["", "Times are wall-clock for /verify (cold cache = live web search, page fetches and NLI on an M1 CPU/MPS; "
           "0 s = served from cache)."]
    with open("reports/SMOKE_TESTS.md", "w") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    main(ap.parse_args().base)
