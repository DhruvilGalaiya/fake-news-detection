"""Fast, model-free linguistic signals (regex / lexicon based, ~0.2 ms per document).

These capture *how* something is written - sensational, emotional, unattributed - which is what
misinformation tends to look like regardless of topic. They're used three ways: as features in the
meta-model, as human-readable reasons in the verdict, and in EDA.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from verilens.features.clean import split_sentences

WORD = re.compile(r"[A-Za-z']+")

HEDGES = {"allegedly", "reportedly", "apparently", "supposedly", "rumored", "rumoured", "claims", "claimed",
          "might", "may", "could", "possibly", "perhaps", "unconfirmed", "sources say", "some say"}
INTENSIFIERS = {"very", "extremely", "totally", "absolutely", "completely", "utterly", "literally", "truly",
                "incredibly", "massive", "huge", "enormous", "insane", "unbelievable", "shocking", "stunning",
                "horrific", "terrifying", "outrageous", "devastating", "explosive", "bombshell", "epic"}
ATTRIBUTION = re.compile(
    r"\b(said|says|told|according to|stated|announced|confirmed|reported|spokes(?:man|woman|person)|"
    r"in a statement|press release|data from|study (?:published|found)|researchers|officials?)\b", re.I)
CLICKBAIT = re.compile(
    r"\b(you won'?t believe|what happens next|this is why|here'?s why|the reason why|will shock you|"
    r"goes viral|breaking|must see|must watch|watch:|just did|destroys|slams|blasts|epic|exposed|"
    r"the truth about|they don'?t want you to know|mainstream media won'?t|share before|"
    r"wake up|sheeple|deep state|cover[- ]?up|banned video|doctors hate|miracle|secret|leaked|"
    r"\d+ (?:things|reasons|ways|signs|facts))\b", re.I)
LOADED = re.compile(
    r"\b(traitor|treason|evil|disgusting|disgraceful|corrupt|crooked|liar|lying|thug|radical|"
    r"extremist|fascist|communist|marxist|nazi|tyrant|tyranny|regime|propaganda|globalist|elite|"
    r"puppet|hoax|scam|rigged|fraud|witch hunt|lunatic|idiot|moron|pathetic|sick|vile|terror)\w*\b", re.I)
CONSPIRACY = re.compile(
    r"\b(deep state|new world order|illuminati|plandemic|chemtrails?|false flag|crisis actors?|"
    r"big pharma|mind control|population control|depopulation|microchip|5g|reptilian|qanon|"
    r"great reset|they don'?t want you|wake up|cover[- ]?up|suppressed|censored)\b", re.I)
FIRST_SECOND = re.compile(r"\b(i|me|my|we|us|our|you|your|yours)\b", re.I)


def _syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def style_features(text: str, title: str = "") -> dict[str, float]:
    text = text or ""
    words = WORD.findall(text)
    n_words = max(1, len(words))
    sents = split_sentences(text) or [text]
    n_sents = max(1, len(sents))
    letters = [c for c in text if c.isalpha()]
    n_letters = max(1, len(letters))
    lower_words = [w.lower() for w in words]
    syll = sum(_syllables(w) for w in words[:3000])
    headline = title or (sents[0] if sents else "")
    head_words = WORD.findall(headline)

    return {
        "n_words": float(len(words)),
        "log_n_words": math.log1p(len(words)),
        "avg_sentence_len": len(words) / n_sents,
        "avg_word_len": sum(len(w) for w in words) / n_words,
        "type_token_ratio": len(set(lower_words[:1000])) / max(1, min(len(lower_words), 1000)),
        "flesch_reading_ease": 206.835 - 1.015 * (len(words[:3000]) / n_sents) - 84.6 * (syll / max(1, len(words[:3000]))),
        "caps_ratio": sum(c.isupper() for c in letters) / n_letters,
        "all_caps_words": sum(1 for w in words if len(w) > 2 and w.isupper()) / n_words,
        "exclamation_rate": text.count("!") / n_sents,
        "question_rate": text.count("?") / n_sents,
        "quote_rate": (text.count('"') + text.count("“") + text.count("”")) / n_sents,
        "hedge_rate": sum(w in HEDGES for w in lower_words) / n_words * 100,
        "intensifier_rate": sum(w in INTENSIFIERS for w in lower_words) / n_words * 100,
        "attribution_rate": len(ATTRIBUTION.findall(text)) / n_sents,
        "first_second_person_rate": len(FIRST_SECOND.findall(text)) / n_words * 100,
        "loaded_language_rate": len(LOADED.findall(text)) / n_words * 100,
        "conspiracy_terms": float(len(CONSPIRACY.findall(text))),
        "clickbait_hits": float(len(CLICKBAIT.findall(headline)) + 0.5 * len(CLICKBAIT.findall(text[:2000]))),
        "headline_caps_ratio": (sum(1 for w in head_words if w.isupper() and len(w) > 1) / max(1, len(head_words))),
        "headline_exclaim": float("!" in headline),
        "number_rate": len(re.findall(r"\d", text)) / n_letters * 100,
    }


STYLE_COLUMNS = list(style_features("Example text. Another one.").keys())


def style_frame(texts, titles=None) -> pd.DataFrame:
    titles = titles if titles is not None else [""] * len(texts)
    rows = [style_features(t, h) for t, h in zip(texts, titles, strict=True)]
    return pd.DataFrame(rows, columns=STYLE_COLUMNS).astype(np.float32)


def clickbait_score(f: dict[str, float]) -> float:
    """0-1 headline sensationalism score from style features (interpretable, rule-based)."""
    z = (1.2 * f["clickbait_hits"] + 3.0 * f["headline_caps_ratio"] + 1.0 * f["headline_exclaim"]
         + 0.6 * min(f["exclamation_rate"], 3) + 0.4 * min(f["intensifier_rate"], 5) - 1.5)
    return float(1 / (1 + math.exp(-z)))


def manipulation_score(f: dict[str, float]) -> float:
    """0-1 'manipulative language' score: loaded words, conspiracy vocabulary, lack of attribution."""
    z = (0.9 * min(f["loaded_language_rate"], 4) + 0.8 * min(f["conspiracy_terms"], 4)
         + 0.5 * min(f["intensifier_rate"], 5) + 0.5 * min(f["exclamation_rate"], 3)
         - 1.2 * min(f["attribution_rate"], 2) - 1.0)
    return float(1 / (1 + math.exp(-z)))
