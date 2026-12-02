"""Text normalisation for sparse (TF-IDF) models.

The original pipeline (lowercase -> noise removal -> tokenise -> stop-words -> lemmatise) is kept,
but stop-word removal and lemmatisation are optional: with word+char n-grams they slightly *hurt*
accuracy (negations such as "not" are stop-words) and cost minutes on 150k documents.
Transformers receive the raw (scrubbed) text instead.
"""

from __future__ import annotations

import re
from functools import lru_cache

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_ALNUM = re.compile(r"[^a-z0-9'\s]")
_NUM = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_WS = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _nltk_tools():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    keep = {"not", "no", "nor", "never", "against", "only", "very", "nothing", "none", "cannot"}
    lemmatizer = None
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer

        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
    except Exception:  # noqa: BLE001 - lemmatisation is optional
        lemmatizer = None
    return set(ENGLISH_STOP_WORDS) - keep, lemmatizer


def clean_for_tfidf(text: str, remove_stopwords: bool = False, lemmatize: bool = False) -> str:
    t = (text or "").lower()
    t = _URL.sub(" ", t)
    t = _NUM.sub(" 0 ", t)  # keep "a number was here" without memorising specific numbers
    t = _NON_ALNUM.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    if remove_stopwords or lemmatize:
        stop, lem = _nltk_tools()
        toks = t.split()
        if remove_stopwords:
            toks = [w for w in toks if w not in stop]
        if lemmatize and lem is not None:
            toks = [lem.lemmatize(w) for w in toks]
        t = " ".join(toks)
    return t


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter (no model download)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(])", (text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) > 2]
