"""Optional LLM judge (free tiers): Groq (OpenAI-compatible) or Google Gemini.

Enabled only when GROQ_API_KEY or GEMINI_API_KEY is set. The LLM never sees the web on its own:
it receives the claims and the retrieved evidence and must ground its verdict in them.
Model names are configurable because free-tier model line-ups change often.
"""

from __future__ import annotations

import json
import logging
import os
import re

import httpx

from verilens.config import GEMINI_API_KEY, GROQ_API_KEY

log = logging.getLogger(__name__)
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

PROMPT = """You are a careful fact-checking assistant. Judge the CLAIMS using ONLY the EVIDENCE list.
Rules: prefer fact-checkers and wire services; if evidence is missing or off-topic say "unverified";
never invent sources. Reply with JSON only:
{{"verdict": "true|false|misleading|unverified|satire", "confidence": 0-1, "rationale": "<= 3 sentences citing evidence numbers like [2]"}}

CLAIMS:
{claims}

EVIDENCE:
{evidence}
"""


def enabled() -> bool:
    return bool(GROQ_API_KEY or GEMINI_API_KEY)


def _format(claims: list[str], evidence: list[dict]) -> str:
    ev = "\n".join(
        f"[{i + 1}] {e['source_name']} ({e['tier']}): {e['title']} -- {(e.get('passage') or e.get('snippet') or '')[:300]}"
        + (f" | rating: {e['rating']}" if e.get("rating") else "")
        for i, e in enumerate(evidence[:10])
    ) or "(none found)"
    return PROMPT.format(claims="\n".join(f"- {c}" for c in claims), evidence=ev)


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"verdict": str(d.get("verdict", "unverified")).lower(), "confidence": float(d.get("confidence", 0.5)),
                "rationale": str(d.get("rationale", ""))[:600]}
    except (ValueError, TypeError):
        return None


async def judge(claims: list[str], evidence: list[dict], timeout: float = 12) -> dict | None:
    if not enabled():
        return None
    prompt = _format(claims, evidence)
    try:
        async with httpx.AsyncClient(timeout=timeout) as c:
            if GROQ_API_KEY:
                r = await c.post("https://api.groq.com/openai/v1/chat/completions",
                                 headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                                 json={"model": GROQ_MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                                       "messages": [{"role": "user", "content": prompt}]})
                text = r.json()["choices"][0]["message"]["content"]
                provider = f"groq:{GROQ_MODEL}"
            else:
                r = await c.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                                 params={"key": GEMINI_API_KEY},
                                 json={"contents": [{"parts": [{"text": prompt}]}],
                                       "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                provider = f"gemini:{GEMINI_MODEL}"
    except Exception as e:  # noqa: BLE001
        log.warning("LLM judge failed: %s", e)
        return None
    out = _parse(text)
    if out:
        out["provider"] = provider
    return out
