"""Sentiment, emotion, subjectivity and political-lean signals.

Two speeds:
* ``vader_scores`` - lexicon based, instant, used for the whole training corpus.
* ``AffectModels`` - transformer pipelines (lazy-loaded) used at inference time and on EDA samples:
    - sentiment : cardiffnlp/twitter-roberta-base-sentiment-latest   (neg / neu / pos)
    - emotion   : j-hartmann/emotion-english-distilroberta-base      (anger, disgust, fear, joy, neutral, sadness, surprise)
    - subjective: cffl/bert-base-styleclassification-subjective-neutral
    - lean      : bucketresearch/politicalBiasBERT                    (left / center / right)
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

from verilens.config import device, gpu_exclusive

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def vader_scores(text: str) -> dict[str, float]:
    s = _vader().polarity_scores((text or "")[:5000])
    return {"vader_neg": s["neg"], "vader_neu": s["neu"], "vader_pos": s["pos"], "vader_compound": s["compound"]}


MODELS = {
    "sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "emotion": "j-hartmann/emotion-english-distilroberta-base",
    "subjectivity": "cffl/bert-base-styleclassification-subjective-neutral",
    "lean": "bucketresearch/politicalBiasBERT",
}


class AffectModels:
    """Lazy wrapper around the HF pipelines. Thread-safe loading; batched inference."""

    def __init__(self, which: tuple[str, ...] = ("sentiment", "emotion", "subjectivity", "lean")):
        self.which = which
        self._pipes: dict = {}
        self._lock = threading.Lock()

    def _pipe(self, name: str):
        if name not in self._pipes:
            with self._lock:
                if name not in self._pipes:
                    from transformers import pipeline

                    log.info("loading %s", MODELS[name])
                    kwargs = {}
                    if name == "lean":  # model card: uses the bert-base-cased tokenizer
                        kwargs["tokenizer"] = "bert-base-cased"
                    self._pipes[name] = pipeline("text-classification", model=MODELS[name], top_k=None,
                                                 device=device(), truncation=True, max_length=512, **kwargs)
        return self._pipes[name]

    @staticmethod
    def _to_dict(scores: list[dict]) -> dict[str, float]:
        return {d["label"].lower(): float(d["score"]) for d in scores}


    @gpu_exclusive
    def analyze(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        texts = [(t or " ")[:2000] for t in texts]
        out: list[dict] = [{} for _ in texts]
        for name in self.which:
            try:
                res = self._pipe(name)(texts, batch_size=batch_size)
            except Exception as e:  # noqa: BLE001 - a missing optional model must not break inference
                log.warning("affect model %s failed: %s", name, e)
                continue
            for i, r in enumerate(res):
                d = self._to_dict(r)
                if name == "lean":  # politicalBiasBERT labels: LABEL_0 left, LABEL_1 center, LABEL_2 right
                    d = {"left": d.get("label_0", 0.0), "center": d.get("label_1", 0.0), "right": d.get("label_2", 0.0)}
                if name == "subjectivity":
                    d = {"subjective": d.get("subjective", d.get("label_1", 0.0)),
                         "neutral": d.get("neutral", d.get("label_0", 0.0))}
                out[i][name] = d
        return out


def summarize_affect(a: dict, vader: dict) -> dict:
    """Collapse raw model outputs into the handful of numbers the brain and UI use."""
    sent = a.get("sentiment", {})
    emo = a.get("emotion", {})
    neg_emotions = sum(emo.get(k, 0.0) for k in ("anger", "disgust", "fear"))
    return {
        "sentiment": max(sent, key=sent.get) if sent else ("negative" if vader["vader_compound"] < -0.3 else
                                                           "positive" if vader["vader_compound"] > 0.3 else "neutral"),
        "sentiment_scores": sent,
        "vader_compound": vader["vader_compound"],
        "dominant_emotion": max(emo, key=emo.get) if emo else None,
        "emotion_scores": emo,
        "emotional_intensity": float(min(1.0, neg_emotions + emo.get("surprise", 0.0) * 0.5)) if emo else abs(vader["vader_compound"]),
        "subjectivity": a.get("subjectivity", {}).get("subjective"),
        "political_lean": a.get("lean"),
    }
