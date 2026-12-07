"""Content analyzer = base models + stacked meta-model.

Base models: calibrated TF-IDF Linear SVM, fine-tuned transformer.
Meta features: base probabilities + stylometric signals + VADER sentiment + length/type.
Meta learner: gradient-boosted trees (sklearn HistGradientBoosting), isotonic-calibrated, trained on the validation split (blending) so that
the base-model probabilities it sees are out-of-sample.
"""

from __future__ import annotations

import logging
import threading

import joblib
import numpy as np
import pandas as pd

from verilens.config import ENABLE_TRANSFORMERS, MODELS_DIR
from verilens.features.affect import vader_scores
from verilens.features.stylometry import STYLE_COLUMNS, style_features

log = logging.getLogger(__name__)
META_PATH = MODELS_DIR / "meta" / "meta.joblib"
VADER_COLUMNS = ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]


def signal_frame(texts: list[str], titles: list[str] | None = None) -> pd.DataFrame:
    titles = titles or [""] * len(texts)
    rows = []
    for t, h in zip(texts, titles, strict=True):
        r = style_features(t, h)
        r.update(vader_scores(t))
        r["is_claim"] = float(r["n_words"] < 60)
        rows.append(r)
    return pd.DataFrame(rows, columns=STYLE_COLUMNS + VADER_COLUMNS + ["is_claim"]).astype(np.float32)


class ContentAnalyzer:
    """Thread-safe lazy loader for all content models. predict() returns per-document dicts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self.classical = self.transformer = self.meta = None
        self.meta_features: list[str] = []

    def load(self):
        if self._loaded:
            return self
        with self._lock:
            if self._loaded:
                return self
            from verilens.models.classical import ClassicalModel
            from verilens.models.transformer import TransformerClassifier

            self.classical = ClassicalModel.load()
            tr = TransformerClassifier()
            self.transformer = tr if (ENABLE_TRANSFORMERS and tr.available) else None
            if META_PATH.exists():
                bundle = joblib.load(META_PATH)
                needs_tr = "p_transformer" in bundle["features"]
                if needs_tr and self.transformer is None:
                    log.warning("meta-model needs the transformer, which is unavailable; using base models only")
                else:
                    self.meta, self.meta_features = bundle["model"], bundle["features"]
            self._loaded = True
        return self

    def predict(self, texts: list[str], titles: list[str] | None = None, explain: bool = False) -> list[dict]:
        self.load()
        titles = titles or [""] * len(texts)
        full = [f"{h}. {t}" if h and not t.startswith(h[:30]) else t for t, h in zip(texts, titles, strict=True)]
        p_svm = self.classical.predict_proba(full)
        p_tr = self.transformer.predict_proba(full) if self.transformer else None
        sig = signal_frame(full, titles)
        if self.meta is not None:
            X = sig.copy()
            X["p_linear_svm"] = p_svm
            if p_tr is not None:
                X["p_transformer"] = p_tr
            p_real = self.meta.predict_proba(X[self.meta_features])[:, 1]
        else:
            p_real = (p_svm + p_tr) / 2 if p_tr is not None else p_svm
        out = []
        for i in range(len(full)):
            d = {
                "p_fake": float(1 - p_real[i]),
                "components": {"linear_svm_p_fake": float(1 - p_svm[i]),
                               **({"transformer_p_fake": float(1 - p_tr[i])} if p_tr is not None else {})},
                "style": {k: float(sig.iloc[i][k]) for k in sig.columns},
                "text_type": "claim" if sig.iloc[i]["is_claim"] else "article",
            }
            if explain:
                d["explanation"] = self.explain(full[i])
            out.append(d)
        return out

    def explain(self, text: str) -> dict:
        exp = {"tfidf_terms": self.classical.explain(text)}
        if self.transformer is not None:
            try:
                exp["transformer_tokens"] = self.transformer.explain(text)
            except Exception as e:  # noqa: BLE001
                log.warning("transformer explanation failed: %s", e)
        return exp
